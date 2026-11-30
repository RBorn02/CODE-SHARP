"""SkillSampler: the FM calls that propose, implement, refine and judge novel skills and mutations."""
from openai import OpenAI
from string import Template
from typing import Dict, List
import random
import os

from codesharp.parsing import (
    format_skill_repertoire,
    format_skill_repertoire_dict,
    extract_skill_functions,
    extract_skill_proposal,
    extract_mutation_proposal,
    extract_judge_decision,
    load_heuristics
)
from codesharp.print_utils import (
    print_novel_skill_proposals,
    print_mutation_proposals,
    print_implemented_skills,
    print_judge_decision
)


class SkillSampler:
    """
    Unified sampler that proposes both novel skills and mutations in parallel.
    """
    def __init__(self, config, client: OpenAI):
        self.config = config
        self.client = client

        # Models & Params
        self.code_model = config["code_model"]
        self.proposal_model = config["proposal_model"]
        self.judge_model = config["judge_model"]
        self.temperature = config.get("sampler_temperature", 0.6)
        self.top_p = config.get("sampler_top_p", 0.95)
        
        # Token limits
        self.max_proposal_tokens = config.get("max_proposal_tokens", 4096)
        self.max_implementation_tokens = config.get("max_implementation_tokens", 4096)
        self.max_judgement_tokens = config.get("max_judgement_tokens", 1024)

        # Counts
        self.num_novel_proposals = config["num_proposals"]
        self.num_mutation_proposals = config["num_mutation_proposals"]
        
        # Templates
        self.template_start = "<|im_start|>assistant\nYou are a very useful assistant. Please reason step by step to solve the users task.<|im_end|>\n<|im_start|>user\n"
        self.template_end = "<|im_end|>\n<|im_start|>assistant\n"
        
        self._load_prompts(config)

        self.skill_categories = [
            "Navigation: Navigation skills aim at giving the agent the ability to explore the environment and find specific stationary objects, descending or ascending to different floors, raw materials, resources or mobs present in the environment. As the environment has multiple levels, ensure in the success condition that the agent is on the intended level.",
            "Resource Gathering: Resource gathering skills should give the agent the ability to mine raw materials after locating them to use them for crafting or survival.",
            "Crafting: Crafting skills should aim at allowing the agent to craft increasingly powerful tools based previously gathered resources.",
            "Fighting: Fighting skills should give the agent the ability to attack and defeat individual the individual mobs that the agent can encounter in the environment on the different floors.",
        ]
        self.iteration = 0

    def _load_prompts(self, config):
        prompts_folder = config["prompts_folder"]
        
        # Novel Skill Prompts
        with open(os.path.join(prompts_folder, config["prompt_novel_candidate"]), "r") as f:
            self.candidate_proposal_template = Template(f.read())
        with open(os.path.join(prompts_folder, config["prompt_skill_class_definition"]), "r") as f:
            self.candidate_class_template = Template(f.read())
        with open(os.path.join(prompts_folder, config["prompt_novelty_judge"]), "r") as f:
            self.novelty_judge_template = Template(f.read())
            
        # Mutation Prompts
        with open(os.path.join(prompts_folder, config["prompt_skill_mutation"]), "r") as f:
            self.mutation_proposal_template = Template(f.read())
        with open(os.path.join(prompts_folder, config["prompt_evolution_class_definition"]), "r") as f:
            self.mutation_class_template = Template(f.read())
        with open(os.path.join(prompts_folder, config["prompt_mutation_heuristics"]), "r") as f:
            self.mutation_heuristics = load_heuristics(f.read())
            
        # Shared/Other
        with open(os.path.join(prompts_folder, config["prompt_environment_description"]), "r") as f:
            self.environment_description = f.read()
        with open(os.path.join(prompts_folder, config["prompt_syntax_error_refinement"]), "r") as f:
            self.syntax_error_iteration_template = Template(f.read())

    def sample_all(self, 
                   skill_repertoire: Dict, 
                   skill_dicts_repertoire: Dict,
                   skill_performance: Dict,
                   failed_proposals: List,
                   failed_elites: Dict,
                   mutation_parents: List[Dict]): # List of {name, code, dict}
        """
        Main entry point. Generates prompts for both novel and mutation proposals,
        queries the LLM in parallel (batched), and processes results.
        """
        self.iteration += 1
        print(f"SAMPLER ITERATION {self.iteration}")
        
        # 1. Prepare Prompts
        failed_proposals = failed_proposals[-5:]
        novel_prompts = self._prepare_novel_prompts(skill_dicts_repertoire, skill_performance, failed_proposals)
        mutation_prompts_map = self._prepare_mutation_prompts(skill_dicts_repertoire, mutation_parents, failed_elites)
        
        # Flatten mutation prompts for batching
        all_mutation_prompts = []
        mutation_prompt_metadata = [] # To track which parent/heuristic each prompt belongs to
        
        for parent_info in mutation_prompts_map:
            for prompt_data in parent_info["prompts"]:
                all_mutation_prompts.append(prompt_data["prompt"])
                mutation_prompt_metadata.append({
                    "parent_name": parent_info["parent_name"],
                    "heuristic_name": prompt_data["heuristic_name"],
                    "mutation_index": prompt_data["mutation_index"]
                })

        # 2. Query LLM (Proposals): all novel and mutation prompts in one batch
        novel_proposals_raw = []
        mutation_proposals_raw = []

        combined_prompts = novel_prompts + all_mutation_prompts
        if combined_prompts:
            print(f"Querying for {len(combined_prompts)} total proposals (OpenAI Batch)...")
            raw_texts = self._query_openai_batch(combined_prompts)

            # Split results
            num_novel = len(novel_prompts)
            novel_texts = raw_texts[:num_novel]
            mutation_texts = raw_texts[num_novel:]

            # Parse
            novel_proposals_raw = [extract_skill_proposal(t) for t in novel_texts]
            mutation_proposals_raw = [extract_mutation_proposal(t) for t in mutation_texts]

        # 3. Process Proposals
        novel_proposals_dict = self._process_novel_proposals(novel_proposals_raw, skill_dicts_repertoire)
        mutation_proposals_dict = self._process_mutation_proposals(mutation_proposals_raw, mutation_prompt_metadata)
        
        print_novel_skill_proposals(novel_proposals_dict)
        print_mutation_proposals(mutation_proposals_dict)
        # 4. Implement Proposals (Batched)
        # We can batch implementation requests for both types
        implementation_prompts = []
        implementation_metadata = [] # {type: 'novel'|'mutation', key: ...}
        
        # Novel Implementations
        for key, proposal in novel_proposals_dict.items():
            prompt = self.candidate_class_template.substitute(
                skill_repertoire=format_skill_repertoire(skill_repertoire),
                skill_repertoire_dicts=skill_dicts_repertoire,
                skill_proposal_one=proposal,
                environment_description=self.environment_description,
                skill_index=proposal["Skill Index"],
            )
            implementation_prompts.append(self.template_start + prompt + self.template_end)
            implementation_metadata.append({"type": "novel", "key": key})
            
        # Mutation Implementations
        # The parent code is the version the mutation was proposed for (its elite, if it has one).
        mutation_parent_codes = {parent["name"]: parent["code"] for parent in mutation_parents}
        for key, proposal in mutation_proposals_dict.items():
            # Find parent code
            parent_name = proposal.get("Parent Skill")  # set in _process_mutation_proposals
            parent_code = mutation_parent_codes.get(parent_name, skill_repertoire.get(parent_name, ""))
            # Mutations inherit the parent's skill index. Fall back to the repertoire dict
            # if the LLM-generated mutation proposal omitted it.
            parent_skill_index = proposal.get("Skill Index")
            if parent_skill_index is None and parent_name in skill_dicts_repertoire:
                parent_skill_index = skill_dicts_repertoire[parent_name].get("Skill Index", 0)

            prompt = self.mutation_class_template.substitute(
                skill_repertoire=format_skill_repertoire(skill_repertoire),
                sampled_parent_skill=parent_code,
                mutation_proposal=proposal,
                environment_description=self.environment_description,
                skill_index=parent_skill_index,
            )
            implementation_prompts.append(self.template_start + prompt + self.template_end)
            implementation_metadata.append({"type": "mutation", "key": key})
            
        # Query Implementations
        implementations_raw = []
        if implementation_prompts:
            print(f"Implementing {len(implementation_prompts)} skills...")
            implementations_raw = self._query_implementations(implementation_prompts)
            
        # Map implementations back
        novel_implementations = {}
        mutation_implementations = {}
        
        for i, code_text in enumerate(implementations_raw):
            meta = implementation_metadata[i]
            extracted = extract_skill_functions(code_text)
            
            if extracted:
                if meta["type"] == "novel":
                    # A novel skill must not reuse the name of an archive skill: it would
                    # replace that skill (and its index, which other skills may use as a prerequisite).
                    existing = [name for name in extracted if name in skill_repertoire]
                    if existing:
                        print(f"Dropping novel {meta['key']}: {existing} already in the archive")
                        continue
                    novel_implementations[meta["key"]] = extracted
                else:
                    mutation_implementations[meta["key"]] = extracted
            else:
                print(f"Failed to extract code for {meta['type']} {meta['key']}")
        
        print_implemented_skills(novel_implementations)
        print_implemented_skills(mutation_implementations)
        # 5. Judge Novel Proposals (mutations are auto-accepted, not judged)

        final_novel_code, final_novel_dicts = {}, {}
        final_mutation_code, final_mutation_dicts = {}, {}

        # Mutations: skip judging and return all implemented proposals
        if mutation_implementations:
            print(f"Returning {len(mutation_implementations)} mutation implementations without judging.")
            imp_counter = 0
            for key, code in mutation_implementations.items():
                skill_name = list(code.keys())[0]
                final_mutation_code["mutation_{}".format(imp_counter)] = code
                original_proposal = mutation_proposals_dict.get(key)
                if original_proposal:
                    p_dict = original_proposal.copy()
                    p_dict["Skill Name"] = skill_name
                    final_mutation_dicts["mutation_{}".format(imp_counter)] = p_dict
                    imp_counter += 1

        # Novel: run the novelty judge
        filtered_novel_proposals = {}
        if novel_implementations:
            filtered_novel_proposals = {k: novel_proposals_dict[k] for k in novel_implementations}
            proposal_names = [p["Skill Name"] for p in filtered_novel_proposals.values()]

            novel_judge_prompt = self._prepare_novelty_judge_prompt(
                filtered_novel_proposals, novel_implementations, proposal_names,
                skill_performance, failed_proposals, skill_repertoire
            )

            print("Judging novel skill proposals...")
            judging_responses = self._query_openai_batch([novel_judge_prompt], is_judge=True)
            response_text = judging_responses[0] if judging_responses else ""
            code, dicts = self._parse_novelty_judge_response(
                response_text, filtered_novel_proposals, novel_implementations
            )
            if code:
                final_novel_code.update(code)
                final_novel_dicts.update(dicts)
                print_judge_decision(dicts, is_mutation=False)

        if len(list(final_mutation_code.keys())) == 0:
            final_mutation_code = None
            final_mutation_dicts = None
        
        if len(list(final_novel_code.keys())) == 0:
            final_novel_code = None
            final_novel_dicts = None
            
        return {
            "novel": {"code": final_novel_code, "dict": final_novel_dicts},
            "mutation": {"code": final_mutation_code, "dict": final_mutation_dicts}
        }

    # --- Helper Methods ---
    
    def _prepare_mutation_prompts(self, skill_dicts_repertoire, mutation_parents, failed_elites):
        skill_repertoire_dict_str = format_skill_repertoire_dict(skill_dicts_repertoire)
        mapped_prompts = []
        
        for parent in mutation_parents:
            parent_prompts = []
            parent_name = parent["name"]
            previous_failures = failed_elites.get(parent_name, "No previous mutation proposals")
            
            for p in range(self.num_mutation_proposals):
                heuristic_name = random.choice(list(self.mutation_heuristics.keys()))
                heuristic_def = self.mutation_heuristics[heuristic_name]["description"]
                
                prompt = self.mutation_proposal_template.substitute(
                    skill_repertoire=skill_repertoire_dict_str,
                    sampled_parent_skill=parent["dict"],
                    sampled_parent_skill_code=parent["code"],
                    heuristic_name=heuristic_name,
                    heuristic=heuristic_def,
                    previous_failed_elites=previous_failures,
                    environment_description=self.environment_description,
                    mutation_index=p
                )
                parent_prompts.append({
                    "prompt": prompt,
                    "heuristic_name": heuristic_name,
                    "mutation_index": p
                })
            
            mapped_prompts.append({"parent_name": parent_name, "prompts": parent_prompts})
            
        return mapped_prompts

    def _prepare_novel_prompts(self, skill_dicts_repertoire, skill_performance, failed_proposals):
        prompts = []
        for i in range(self.num_novel_proposals):
            sampled_category = random.choice(self.skill_categories)
            prompt = self.candidate_proposal_template.substitute(
                skill_repertoire=format_skill_repertoire_dict(skill_dicts_repertoire),
                environment_description=self.environment_description,
                category=sampled_category,
                success_rates=skill_performance,
                failed_proposals=failed_proposals,
            )
            prompts.append(prompt)
        return prompts

    def _process_novel_proposals(self, raw_proposals, skill_dicts_repertoire):
        processed = {}
        if skill_dicts_repertoire:
            highest_skill_index = max(int(skill_dict["Skill Index"]) for skill_dict in skill_dicts_repertoire.values())
        else:
            highest_skill_index = -1
        for i, p in enumerate(raw_proposals):
            if p and isinstance(p, dict):
                key = f"proposal {i}"
                p["Proposal Index"] = i
                p["Skill Index"] = highest_skill_index + i + 1
                processed[key] = p
        return processed

    def _process_mutation_proposals(self, raw_proposals, metadata):
        processed = {}
        for i, p in enumerate(raw_proposals):
            if p and isinstance(p, dict):
                # Add metadata back
                meta = metadata[i]
                key = f"proposal {meta['parent_name']}_{meta['mutation_index']}_{i}"
                p["Parent Skill"] = meta["parent_name"]
                processed[key] = p
        return processed

    def _query_implementations(self, prompts):
        try:
            completion = self.client.completions.create(
                model=self.code_model,
                max_tokens=self.max_implementation_tokens,
                prompt=prompts,
                temperature=self.temperature,
                top_p=self.top_p
            )
            results = [""] * len(prompts)
            for choice in completion.choices:
                if choice.index < len(results):
                    results[choice.index] = choice.text
            return results
        except Exception as e:
            print(f"Implementation batch failed: {e}")
            return [""] * len(prompts)

    def _prepare_novelty_judge_prompt(self, proposals, classes, names, performance, failed, repertoire):
        return self.novelty_judge_template.substitute(
            skill_repertoire=format_skill_repertoire(repertoire),
            candidate_dict=proposals,
            candidate_code=classes,
            environment_description=self.environment_description,
            skill_performances=performance,
            failed_proposals=failed,
        )

    def _parse_novelty_judge_response(self, text, proposals, classes):
        judged_code = {}
        judged_dicts = {}

        def accept(idx):
            key = f"proposal {idx}"
            if key in classes:
                # Key code and dict by the implemented class name, which can differ
                # from the proposal's "Skill Name" (as is done for mutations).
                for skill_name, code in classes[key].items():
                    judged_code[skill_name] = code
                    judged_dicts[skill_name] = {**proposals[key], "Skill Name": skill_name}

        try:
            decisions = extract_judge_decision(text)
            if decisions and isinstance(decisions, list):
                for decision in decisions:
                    accept(decision.get("Proposal Index"))
            elif decisions and isinstance(decisions, dict) and "Decision" not in decisions:
                accept(decisions.get("Proposal Index"))

        except Exception as e:
            print(f"Error parsing novelty judge response: {e}")
        return judged_code, judged_dicts

    def _query_openai_batch(self, prompts, is_judge=False):
        max_tokens = self.max_judgement_tokens if is_judge else self.max_proposal_tokens
        try:
            completion = self.client.completions.create(
                model=self.judge_model if is_judge else self.proposal_model,
                max_tokens=max_tokens,
                prompt=prompts,
                temperature=self.temperature,
                top_p=self.top_p
            )
            results = [""] * len(prompts)
            for choice in completion.choices:
                if choice.index < len(results):
                    results[choice.index] = choice.text
            return results
        except Exception as e:
            print(f"OpenAI batch failed: {e}")
            return [""] * len(prompts)

    def iterate_syntax_errors(self,
                            skill_repertoire: Dict, 
                            failed_candidate_code: Dict, 
                            failed_candidate_dict: Dict, 
                            failed_candidate_error: Dict):
        
        skill_repertoire_str = format_skill_repertoire(skill_repertoire)

        # failed_candidate_dict is {name: inner_dict} — unwrap one level to get the actual skill dict
        _inner_dict = failed_candidate_dict
        if failed_candidate_dict and not "Skill Index" in failed_candidate_dict:
            _inner_dict = next(iter(failed_candidate_dict.values()), {})
        _skill_index = _inner_dict.get("Skill Index", 0) if isinstance(_inner_dict, dict) else 0

        prompt = self.syntax_error_iteration_template.substitute(
                            skill_repertoire=skill_repertoire_str,
                            failed_dict=failed_candidate_dict,
                            failed_code=failed_candidate_code,
                            error=failed_candidate_error,
                            environment_description=self.environment_description,
                            skill_index=_skill_index)
        
        full_prompt = self.template_start + prompt + self.template_end
        try:
            proposal_completion = self.client.completions.create(
                model=self.code_model,
                max_tokens=self.max_implementation_tokens,
                prompt=full_prompt,
                temperature=self.temperature,
                top_p=self.top_p,
            )
            raw_text = proposal_completion.choices[0].text
        except Exception as e:
            print(f"API call for skill implementation failed in iteration {self.iteration}: {e}")
            return {}, {}

        candidate_refined_code = {}
        candidate_refined_code_raw = extract_skill_functions(raw_text)
        
        target_skill_name = None
        if failed_candidate_code:
             target_skill_name = list(failed_candidate_code.keys())[0]
        
        for name, code in candidate_refined_code_raw.items():
            final_name = name
            if target_skill_name:
                final_name = target_skill_name
            candidate_refined_code[final_name] = code

        return candidate_refined_code, failed_candidate_dict
