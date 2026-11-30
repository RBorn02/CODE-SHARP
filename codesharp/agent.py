"""PPO agent with a Transformer-XL actor-critic: initialisation, training update and evaluation step."""
import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState
from typing import NamedTuple, Any, Dict
import distrax

from codesharp.transformer_xl.transformerXL import Transformer

class ActorCriticTransformer(nn.Module):
    action_dim: int
    activation: str
    hidden_layers: int
    encoder_size: int
    num_heads: int
    qkv_features: int
    num_layers: int
    gating: bool = False
    gating_bias: float = 0.0

    def setup(self):
        self.activation_fn = nn.relu if self.activation == "relu" else nn.tanh
        self.transformer = Transformer(
            encoder_size=self.encoder_size,
            num_heads=self.num_heads,
            qkv_features=self.qkv_features,
            num_layers=self.num_layers,
            gating=self.gating,
            gating_bias=self.gating_bias,
        )
        self.actor_ln1 = nn.Dense(self.hidden_layers, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))
        self.actor_ln2 = nn.Dense(self.hidden_layers, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))
        self.actor_out = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0))
        self.critic_ln1 = nn.Dense(self.hidden_layers, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))
        self.critic_ln2 = nn.Dense(self.hidden_layers, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))
        self.critic_out = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))

    def __call__(self, memories, obs, mask):
        x, memory_out = self.transformer(memories, obs, mask)
        a = self.actor_ln1(x); a = self.activation_fn(a)
        a = self.actor_ln2(a); a = self.activation_fn(a)
        a = self.actor_out(a)
        pi = distrax.Categorical(logits=a)
        c = self.critic_ln1(x); c = self.activation_fn(c)
        c = self.critic_ln2(c); c = self.activation_fn(c)
        c = self.critic_out(c)
        return pi, jnp.squeeze(c, axis=-1), memory_out

    def model_forward_eval(self, memories, obs, mask):
        x, memory_out = self.transformer.forward_eval(memories, obs, mask)
        a = self.actor_ln1(x); a = self.activation_fn(a)
        a = self.actor_ln2(a); a = self.activation_fn(a)
        a = self.actor_out(a); pi = distrax.Categorical(logits=a)
        c = self.critic_ln1(x); c = self.activation_fn(c)
        c = self.critic_ln2(c); c = self.activation_fn(c)
        c = self.critic_out(c)
        return pi, jnp.squeeze(c, axis=-1), memory_out

    def model_forward_train(self, memories, obs, mask):
        x = self.transformer.forward_train(memories, obs, mask)
        a = self.actor_ln1(x); a = self.activation_fn(a)
        a = self.actor_ln2(a); a = self.activation_fn(a)
        a = self.actor_out(a); pi = distrax.Categorical(logits=a)
        c = self.critic_ln1(x); c = self.activation_fn(c)
        c = self.critic_ln2(c); c = self.activation_fn(c)
        c = self.critic_out(c)
        return pi, jnp.squeeze(c, axis=-1)


class TransformerTrainState(TrainState):
    key: Any
    memories: Any
    init_memories: Any

class TransformerTransition(NamedTuple):
    done: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    memories_mask: jnp.ndarray
    memories_indices: jnp.ndarray
    obs: jnp.ndarray
    info: jnp.ndarray

indices_select = lambda x, y: x[y]
batch_indices_select = jax.vmap(indices_select)
roll_vmap = jax.vmap(jnp.roll, in_axes=(-2, 0, None), out_axes=-2)
batchify = lambda x: jnp.reshape(x, (x.shape[0]*x.shape[1],)+x.shape[2:])


class PPO_Transformer:
    def __init__(self, action_dim: int, config: Dict[str, Any]):
        self.config = config
        self.actor_critic = ActorCriticTransformer(
            action_dim=action_dim,
            activation=config.get("ACTIVATION", "relu"),
            hidden_layers=config["hidden_layers"],
            encoder_size=config["embed_size"],
            num_heads=config["num_heads"],
            qkv_features=config["qkv_features"],
            num_layers=config["num_layers"],
            gating=config.get("gating", False),
            gating_bias=config.get("gating_bias", 0.0),
        )

    def init(self, key, num_envs: int, env, env_params, max_grad: float, learning_rate: float, skill_embedding_dim: int = 0, network_params=None):
        key, subkey = jax.random.split(key)
        base_obs_dim = env.observation_space(env_params).shape[0]
        obs_dim = base_obs_dim + skill_embedding_dim
        init_obs = jnp.zeros((num_envs, obs_dim))
        init_mem = jnp.zeros((num_envs, self.config["window_mem"], self.config["num_layers"], self.config["embed_size"]))
        init_mask = jnp.zeros((num_envs, self.config["num_heads"], 1, self.config["window_mem"] + 1), dtype=jnp.bool_)

        if network_params is None:
            network_params = self.actor_critic.init(subkey, init_mem, init_obs, init_mask)
        
        def linear_schedule(count):
            frac = (1.0 - (count // (self.config["num_minibatches"] * self.config["num_batch_updates"])) / (self.config["num_updates"] * self.config["num_episodes"]))
            return learning_rate * frac
        
        scheduler = optax.linear_schedule(
                    init_value=self.config["learning_rate"],
                    transition_steps=(self.config.get("num_updates", 8) * self.config.get("num_episodes", 1) * self.config.get("num_minibatches", 1) * self.config.get("num_batch_updates", 1)),
                    end_value=self.config["end_learning_rate"])
        
        print(self.config.get("num_updates", 8) * self.config.get("num_episodes", 1) * self.config.get("num_minibatches", 1) * self.config.get("num_batch_updates", 1))

        tx = optax.chain(optax.clip_by_global_norm(max_grad), 
                        optax.scale_by_adam(),
                        optax.scale_by_schedule(scheduler),
                        optax.scale(-1.0))

        train_state = TransformerTrainState.create(
            apply_fn=self.actor_critic.apply,
            params=network_params,
            tx=tx,
            key=key,
            memories=init_mem,
            init_memories=init_mem,
        )
        return train_state

    def train(self, 
            runner_state,
            env, 
            network,
            env_params,
            config):
        
        # TRAIN LOOP
        def _update_step(runner_state, unused):
            
            # COLLECT TRAJECTORIES
            def _env_step(runner_state, unused):
                (train_state, 
                 env_state,
                 wrapper_state,
                 logging_state,
                 memories,
                 memories_mask,
                 memories_mask_idx, 
                 last_obs,
                 done,
                 step_env_currentloop, 
                 rng) = runner_state
                
                # Memory mask index (int32), reset when an episode ends
                memories_mask_idx = jnp.where(
                    done,
                    config["window_mem"],
                    jnp.clip(memories_mask_idx - 1, 0, config["window_mem"])
                ).astype(jnp.int32)
                
                # Reset mask if done (ensure bool)
                memories_mask = jnp.where(
                    done[:, None, None, None],
                    jnp.zeros((config["num_envs"], config["num_heads"], 1, config["window_mem"] + 1), dtype=jnp.bool_),
                    memories_mask
                )
                
                # Boolean one-hot of the mask index, added to the memory mask
                memories_mask_idx_ohot = jax.nn.one_hot(
                    memories_mask_idx, 
                    config["window_mem"] + 1,
                    dtype=jnp.bool_  # Explicitly bool
                )
                
                memories_mask_idx_ohot = memories_mask_idx_ohot[:, None, None, :].repeat(config["num_heads"], 1)
                memories_mask = jnp.logical_or(memories_mask, memories_mask_idx_ohot)
            
                # SELECT ACTION
                rng, _rng = jax.random.split(rng)
                pi, value, memories_out = network.apply(train_state.params, memories, last_obs, memories_mask, method=network.model_forward_eval)
                action = pi.sample(seed=_rng)
                log_prob = pi.log_prob(action)
                
                # ADD THE CACHED ACTIVATIONS IN MEMORIES FOR NEXT STEP
                memories = jnp.roll(memories, -1, axis=1).at[:, -1].set(memories_out)

                # STEP ENV
                rng, _rng = jax.random.split(rng)
                new_obs, new_env_state, reward, new_done, info, new_wrapper_state, new_logging_state = env.step(
                    _rng, 
                    env_state, 
                    action, 
                    env_params, 
                    wrapper_state, 
                    logging_state
                )
                
                memory_indices = jnp.arange(0, config["window_mem"])[None, :] + step_env_currentloop * jnp.ones((config["num_envs"], 1), dtype=jnp.int32)
                transition = TransformerTransition(done, action, value, reward, log_prob, memories_mask.squeeze(), memory_indices, last_obs, info)
                runner_state = (train_state, new_env_state, new_wrapper_state, new_logging_state, memories, memories_mask, memories_mask_idx, new_obs, new_done, step_env_currentloop + 1, rng)
                
                return runner_state, (transition, memories_out)
            
            memories_previous = runner_state[4]
            runner_state, (traj_batch, memories_batch) = jax.lax.scan(_env_step, runner_state, None, config["num_steps"])

            (train_state, env_state, wrapper_state, logging_state, memories, memories_mask, memories_mask_idx, last_obs, done, _, rng) = runner_state
            _, last_val, _ = network.apply(train_state.params, memories, last_obs, memories_mask, method=network.model_forward_eval)

            def _calculate_gae(traj_batch, last_val):
                def _get_advantages(gae_and_next_value, transition):
                    gae, next_value = gae_and_next_value
                    done, value, reward = (transition.done, transition.value, transition.reward)
                    delta = reward + config["gamma"] * next_value * (1 - done) - value
                    gae = (delta + config["gamma"] * config["gae_lambda"] * (1 - done) * gae)
                    return (gae, value), gae
                _, advantages = jax.lax.scan(_get_advantages, (jnp.zeros_like(last_val), last_val), traj_batch, reverse=True, unroll=16)
                return advantages, advantages + traj_batch.value
            advantages, targets = _calculate_gae(traj_batch, last_val)
            
            def _update_epoch(update_state, unused):
                def _update_minbatch(train_state, batch_info):
                    traj_batch, memories_batch, advantages, targets = batch_info
                    def _loss_fn(params, traj_batch, memories_batch, gae, targets):
                        memories_batch = batch_indices_select(memories_batch, traj_batch.memories_indices[:, ::config["window_grad"]]) 
                        memories_batch = batchify(memories_batch)
                        
                        memories_mask = traj_batch.memories_mask.reshape((-1, config["window_grad"],) + traj_batch.memories_mask.shape[2:])
                        memories_mask = jnp.swapaxes(memories_mask, 1, 2)
                        memories_mask = jnp.concatenate((memories_mask, jnp.zeros(memories_mask.shape[:-1] + (config["window_grad"] - 1,), dtype=jnp.bool_)), axis=-1)
                        memories_mask = roll_vmap(memories_mask, jnp.arange(0, config["window_grad"]), -1)
                        
                        obs = traj_batch.obs
                        obs = obs.reshape((-1, config["window_grad"],) + obs.shape[2:])
                        traj_batch, targets, gae = jax.tree_util.tree_map(lambda x: jnp.reshape(x, (-1, config["window_grad"]) + x.shape[2:]), (traj_batch, targets, gae))
                        
                        pi, value = network.apply(params, memories_batch, obs, memories_mask, method=network.model_forward_train)
                        log_prob = pi.log_prob(traj_batch.action)
                        value_pred_clipped = traj_batch.value + (value - traj_batch.value).clip(-config["clip_eps"], config["clip_eps"])
                        value_losses = jnp.square(value - targets)
                        value_losses_clipped = jnp.square(value_pred_clipped - targets)
                        value_loss = (0.5 * jnp.maximum(value_losses, value_losses_clipped).mean())
                        ratio = jnp.exp(log_prob - traj_batch.log_prob)
                        gae = (gae - gae.mean()) / (gae.std() + 1e-8)
                        loss_actor1 = ratio * gae
                        loss_actor2 = (jnp.clip(ratio, 1.0 - config["clip_eps"], 1.0 + config["clip_eps"]) * gae)
                        loss_actor = -jnp.minimum(loss_actor1, loss_actor2)
                        loss_actor = loss_actor.mean()
                        entropy = pi.entropy().mean()
                        total_loss = (loss_actor + config["vf_coef"] * value_loss - config["ent_coef"] * entropy)
                        return total_loss, (value_loss, loss_actor, entropy)

                    grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)
                    total_loss, grads = grad_fn(train_state.params, traj_batch, memories_batch, advantages, targets)
                    train_state = train_state.apply_gradients(grads=grads)
                    return train_state, total_loss

                train_state, traj_batch, memories_batch, advantages, targets, rng = update_state
                rng, _rng = jax.random.split(rng)
                permutation = jax.random.permutation(_rng, config["num_envs"])
                batch = (traj_batch, memories_batch, advantages, targets)
                batch = jax.tree_util.tree_map(lambda x: jnp.swapaxes(x, 0, 1), batch)
                shuffled_batch = jax.tree_util.tree_map(lambda x: jnp.take(x, permutation, axis=0), batch)
                minibatches = jax.tree_util.tree_map(lambda x: jnp.reshape(x, [config["num_minibatches"], -1] + list(x.shape[1:])), shuffled_batch)
                train_state, total_loss = jax.lax.scan(_update_minbatch, train_state, minibatches)
                update_state = (train_state, traj_batch, memories_batch, advantages, targets, rng)
                return update_state, total_loss
            
            memories_batch = jnp.concatenate([jnp.swapaxes(memories_previous, 0, 1), memories_batch], axis=0)
            metric = None
            update_state = (train_state, traj_batch, memories_batch, advantages, targets, rng)
            update_state, loss_info = jax.lax.scan(_update_epoch, update_state, None, config["num_batch_updates"])
            train_state = update_state[0]
            rng = update_state[-1]
            runner_state = (train_state, env_state, wrapper_state, logging_state, memories, memories_mask, memories_mask_idx, last_obs, done, jnp.array(0, dtype=jnp.int32), rng)
            return runner_state, metric

        runner_state, metric = jax.lax.scan(_update_step, runner_state, None, config["num_updates"])
        return runner_state, metric
    
    def eval_step(self, runner_state, env, env_params):
        
        (train_state, env_state, wrapper_state, logging_state, memories, memories_mask, memories_mask_idx, last_obs, done, step_env_currentloop, rng) = runner_state
        
        # Memory mask index (int32), reset when an episode ends
        memories_mask_idx = jnp.where(
            done,
            self.config["window_mem"],
            jnp.clip(memories_mask_idx - 1, 0, self.config["window_mem"])
        ).astype(jnp.int32)
        
        # Reset mask if done
        memories_mask = jnp.where(
            done[:, None, None, None],
            jnp.zeros((self.config["num_envs"], self.config["num_heads"], 1, self.config["window_mem"] + 1), dtype=jnp.bool_),
            memories_mask
        )
        
        # Boolean one-hot of the mask index, added to the memory mask
        memories_mask_idx_ohot = jax.nn.one_hot(
            memories_mask_idx, 
            self.config["window_mem"] + 1,
            dtype=jnp.bool_ # Explicitly bool
        )
        
        memories_mask_idx_ohot = memories_mask_idx_ohot[:, None, None, :].repeat(self.config["num_heads"], 1)
        memories_mask = jnp.logical_or(memories_mask, memories_mask_idx_ohot)

        # SELECT ACTION
        rng, _rng = jax.random.split(rng)
        pi, value, memories_out = self.actor_critic.apply(train_state.params, memories, last_obs, memories_mask, method=self.actor_critic.model_forward_eval)
        action = pi.sample(seed=_rng)
        log_prob = pi.log_prob(action)
        
        # ADD THE CACHED ACTIVATIONS IN MEMORIES FOR NEXT STEP
        memories = jnp.roll(memories, -1, axis=1).at[:, -1].set(memories_out)

        # STEP ENV
        rng, _rng = jax.random.split(rng)
        new_obs, new_env_state, reward, new_done, info, new_wrapper_state, new_logging_state = env.step(
            _rng, 
            env_state, 
            action, 
            env_params, 
            wrapper_state, 
            logging_state
        )
        
        memory_indices = jnp.arange(0, self.config["window_mem"])[None, :] + step_env_currentloop * jnp.ones((self.config["num_envs"], 1), dtype=jnp.int32)
        transition = TransformerTransition(done, action, value, reward, log_prob, memories_mask.squeeze(), memory_indices, last_obs, info)
        runner_state = (train_state, new_env_state, new_wrapper_state, new_logging_state, memories, memories_mask, memories_mask_idx, new_obs, new_done, step_env_currentloop + 1, rng)

        return runner_state, (transition, memories_out)