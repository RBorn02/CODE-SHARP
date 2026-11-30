"""The skill archive: base skills, their elite (mutated) versions, success rates and the saved history."""
from codesharp.skill_tests import test_candidate_skill
import json
import os
import random


class Archive():
    """Skill archive: base skills, their elite (mutated) versions, success rates and history."""

    def initialise(self):
        self.iteration = 0
        self.num_skills = 0
        self.base_skill_repertoire = {}
        self.base_skill_code_repertoire = {}

        self.elite_skill_repertoire = {}
        self.elite_skill_code_repertoire = {}

        self.skill_performance = {}

        self.base_skill_history = []
        self.elite_skill_history = []
        self.failed_proposals_history = []
        self.failed_elites_history = []
        
        self.failed_proposals = []
        self.failed_elites = {}

        self.skill_names = []
        self.last_sampled_skill = None
        self.pytest_test_file = "tests/test_skill_template.py"

    def syntax_check_new_proposals(self, skill_proposal_code, skill_proposal_dict, mutation=False):
        """Perform syntax check on newly proposed skills"""

        base_skill_code_check = self.base_skill_code_repertoire.copy()
        accepted_skill_proposals_code = {}
        accepted_skill_proposals = {}
        proposal_idxs = {}
        failed_proposals_dicts = {}
        failed_proposals_code = {}
        failed_proposals_errors = {}

        for name, code in skill_proposal_code.items():
            if mutation:
                skill_name = skill_proposal_dict[name]["Mutation Name"]
                proposal_dict = skill_proposal_dict[name]
                if isinstance(code, dict):  # Handle mutation code, ugly fix for different dict formats when we initialy recieve code for syntax check vs multiple syntax iterations
                    try:
                        code = code[skill_name]
                    except Exception:
                        try:
                            parent_name = skill_proposal_dict[name]["Skill Name"]
                            code = code[parent_name]
                        except Exception:
                            # Both attempts failed, skip this skill
                            continue
                    
            else:
                proposal_dict = skill_proposal_dict[name]
                skill_name = name
            
            passed, error = test_candidate_skill(base_skill_code_check, skill_name, code, mutation=mutation,
                                                  pytest_test_file=self.pytest_test_file)
            
            if passed:
                accepted_skill_proposals_code[name] = code
                accepted_skill_proposals[name] = proposal_dict
                base_skill_code_check[name] = code
                # Handle both Skill Index and Mutation Index
                proposal_idxs[name] = proposal_dict["Skill Index"]
            else:
                failed_proposals_dicts[name] = proposal_dict
                failed_proposals_code[name] = code
                failed_proposals_errors[name] = error

        return (accepted_skill_proposals_code, accepted_skill_proposals, proposal_idxs), (failed_proposals_code, failed_proposals_dicts, failed_proposals_errors)
    
    def add_new_proposals(self, skill_proposal_code, skill_proposal_dict, accepted_proposal_names, proposal_scores):
        
        for skill in accepted_proposal_names:
            self.base_skill_repertoire[skill] = skill_proposal_dict[skill]
            self.base_skill_code_repertoire[skill] = skill_proposal_code[skill]
            self.skill_performance[skill] = proposal_scores[skill]
            self.skill_names.append(skill)
            self.num_skills += 1
    
    def update_elites(self, elite_dict, elite_code, score, parent_skill):
        self.skill_performance[parent_skill] = score
        self.elite_skill_repertoire[parent_skill] = elite_dict
        self.elite_skill_code_repertoire[parent_skill] = elite_code
    
    def update_archive_history(self):
        self.iteration += 1
        # Append to skill history
        self.base_skill_history.append({"iteration": self.iteration, 
                                    "skills": self.base_skill_code_repertoire.copy(),
                                    "skill_dicts": self.base_skill_repertoire.copy(),
                                    "skill_performances": self.skill_performance.copy()})
        
        self.elite_skill_history.append({"iteration": self.iteration, 
                                    "skills": self.elite_skill_code_repertoire.copy(),
                                    "skill_dicts": self.elite_skill_repertoire.copy()})

        self.failed_proposals_history.append({"iteration": self.iteration,
                                              "failed_proposals": self.failed_proposals.copy()})
        
        self.failed_elites_history.append({"iteration": self.iteration,
                                           "failed_elites": self.failed_elites.copy()})
    

    def load_archive(self,  base_history_path, elite_history_path, iteration=-1):
        # Load base skills history
        with open(base_history_path, 'r') as f:
            base_history = json.load(f)
        
        # Restore state from the last entry in the history
        if iteration == -1:
            idx = len(base_history) - 1
        else:
            idx = iteration
            
        last_state = base_history[idx]
        self.base_skill_history = base_history[:idx+1]
        self.base_skill_repertoire = last_state["skill_dicts"].copy()
        self.base_skill_code_repertoire = last_state["skills"].copy()
        self.skill_performance = last_state["skill_performances"].copy()
        
        self.skill_names = list(self.base_skill_repertoire.keys())
        self.num_skills = len(self.skill_names)
        # History iterations are 1-based (entry k is saved after loop index k-1),
        # so the next loop index to run equals the last saved iteration.
        start_iteration = last_state["iteration"]
        self.iteration = start_iteration
        print(f"Loaded {self.num_skills} base skills.")
        # Load elite skills history if the file exists
        if os.path.exists(elite_history_path):
            with open(elite_history_path, 'r') as f:
                elite_history = json.load(f)
            
            if iteration == -1:
                 e_idx = len(elite_history) - 1
            else:
                 e_idx = iteration
            
            self.elite_skill_history = elite_history[:e_idx+1]
            self.elite_skill_code_repertoire = elite_history[e_idx]["skills"].copy()
            # Histories written before elite dicts were saved only have the code;
            # fall back to the parent's dict there.
            self.elite_skill_repertoire = elite_history[e_idx].get("skill_dicts") or {
                name: self.base_skill_repertoire.get(name, {}) for name in self.elite_skill_code_repertoire
            }
            print(f"Loaded {len(self.elite_skill_code_repertoire)} elite skills.")
        return start_iteration 

    def load_failed_histories(self, failed_proposals_path, failed_mutations_path):
        if os.path.exists(failed_proposals_path):
            with open(failed_proposals_path, 'r') as f:
                self.failed_proposals_history = json.load(f)
            if self.failed_proposals_history:
                self.failed_proposals = self.failed_proposals_history[-1]["failed_proposals"].copy()
            print(f"Loaded {len(self.failed_proposals)} failed novel skill proposals.")

        if os.path.exists(failed_mutations_path):
            with open(failed_mutations_path, 'r') as f:
                self.failed_elites_history = json.load(f)
            if self.failed_elites_history:
                self.failed_elites = self.failed_elites_history[-1]["failed_elites"].copy()
            print(f"Loaded failed mutations for {len(self.failed_elites)} skills.")

    def get_state(self):
        """Returns the current state of the archive as a dictionary."""
        return {
            "iteration": self.iteration,
            "num_skills": self.num_skills,
            "base_skill_repertoire": self.base_skill_repertoire.copy(),
            "base_skill_code_repertoire": self.base_skill_code_repertoire.copy(),
            "elite_skill_repertoire": self.elite_skill_repertoire.copy(),
            "elite_skill_code_repertoire": self.elite_skill_code_repertoire.copy(),
            "skill_performance": self.skill_performance.copy(),
            "failed_proposals": self.failed_proposals.copy(),
            "failed_elites": self.failed_elites.copy(),
            "skill_names": self.skill_names.copy(),
            "pytest_test_file": self.pytest_test_file,
            # We don't pass embeddings or history as they can be recomputed or are not needed for the step
            # History is only for saving, which the main process does.
        }

    def load_state(self, state):
        """Restores the archive state from a dictionary."""
        self.iteration = state["iteration"]
        self.num_skills = state["num_skills"]
        self.base_skill_repertoire = state["base_skill_repertoire"]
        self.base_skill_code_repertoire = state["base_skill_code_repertoire"]
        self.elite_skill_repertoire = state["elite_skill_repertoire"]
        self.elite_skill_code_repertoire = state["elite_skill_code_repertoire"]
        self.skill_performance = state["skill_performance"]
        self.failed_proposals = state["failed_proposals"]
        self.failed_elites = state["failed_elites"]
        self.skill_names = state["skill_names"]
        self.pytest_test_file = state.get("pytest_test_file", "tests/test_skill_template.py")

    def sample_parent_skill(self, success_rate_cutoff):
        eligible_skills = {
            skill: rate
            for skill, rate in self.skill_performance.items()
            if 0 < rate <= success_rate_cutoff
        }

        if not eligible_skills:
            eligible_skills = {s: r for s, r in self.skill_performance.items() if r > 0} or self.skill_performance.copy()

        # 2. Prepare for weighted sampling
        skills = list(eligible_skills.keys())
        
        # Optimization: If only one skill is eligible, we must return it to avoid infinite loop
        if len(skills) == 1:
            self.last_sampled_skill = skills[0]
            return skills[0]

        # Optimization: Filter out the last sampled skill if possible to ensure diversity
        if self.last_sampled_skill in eligible_skills:
            del eligible_skills[self.last_sampled_skill]
            skills = list(eligible_skills.keys())
        
        # Calculate weights as the inverse of the success rate (uniform if all rates are 0)
        weights = [1 / max(eligible_skills[s], 1e-6) for s in skills]

        # 3. Sample one skill using the calculated weights
        sampled_skill = random.choices(skills, weights=weights, k=1)[0]
        self.last_sampled_skill = sampled_skill
        return sampled_skill
