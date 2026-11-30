"""Console output for proposals, implemented skills, judge decisions and success rates."""
def print_formatted_block(title, content, color_code="\033[94m"):
    """Prints content separated by lines."""
    reset_code = "\033[0m"
    width = 80
    separator = f"{color_code}{'-' * width}{reset_code}"
    
    print(separator)
    print(f"{color_code}{title}{reset_code}")
    print(f"{color_code}{content}{reset_code}")

def print_novel_skill_proposals(proposals_dict):
    """Pretty prints novel skill proposals."""
    print("\n" + "="*80)
    print(" NOVEL SKILL PROPOSALS ".center(80, "="))
    print("="*80 + "\n")
    
    for key, proposal in proposals_dict.items():
        if not isinstance(proposal, dict):
            continue
        title = f"Proposal: {proposal.get('Skill Name', 'Unknown')}"
        content = []
        content.append(f"Type: {proposal.get('Skill Type', 'N/A')}")
        content.append(f"Description: {proposal.get('Skill Description', 'N/A')}")
        content.append(f"Skill Index: {proposal.get('Skill Index', 'N/A')}")
        content.append(f"Reward: {proposal.get('Assigned Reward', 'N/A')}")
        content.append(f"Success Condition: {proposal.get('Success Condition', 'N/A')}")
        content.append(f"Starting Conditions: {proposal.get('Starting Conditions', 'N/A')}")
        
        print_formatted_block(title, "\n".join(content), color_code="\033[38;5;208m") # Orange

def print_mutation_proposals(proposals_dict):
    """Pretty prints mutation proposals."""
    print("\n" + "="*80)
    print(" MUTATION PROPOSALS ".center(80, "="))
    print("="*80 + "\n")
    
    for key, proposal in proposals_dict.items():
        if not isinstance(proposal, dict):
            continue   

        # Handle flat dict structure
        skill_name = proposal.get("Skill Name", "Unknown")
        mutation_name = proposal.get("Mutation Name", "Unknown")
        
        title = f"Mutation: {mutation_name} (Base: {skill_name})"
        content = []
        content.append(f"Description: {proposal.get('Mutation Description', 'N/A')}")
        content.append(f"Reward: {proposal.get('Assigned Reward', 'N/A')}")
        content.append(f"Success Condition: {proposal.get('Success Condition', 'N/A')}")
        content.append(f"Parent Starting Conditions: {proposal.get('Parent Starting Conditions', 'N/A')}")
        content.append(f"Mutation Starting Conditions: {proposal.get('Mutation Starting Conditions', 'N/A')}")
        
        print_formatted_block(title, "\n".join(content), color_code="\033[38;5;208m") # Magenta

def print_implemented_skills(skill_classes):
    """Pretty prints implemented skills."""
    print("\n" + "-"*80)
    print(" IMPLEMENTED SKILLS ".center(80, "-"))
    print("-"*80 + "\n")
    
    if not skill_classes:
        print("No skills implemented.")
        return

    for key, code_dict in skill_classes.items():
        for name, code in code_dict.items():
            print(f"✅ Implemented: {name}")
            # Print the full code
            print(f"\033[90m{code}\033[0m") # Grey

def print_judge_decision(decision_dict, is_mutation=False):
    """Pretty prints the judge's decision."""
    print("\n" + "*"*80)
    print(" JUDGE DECISION ".center(80, "*"))
    print("*"*80 + "\n")
    
    if not decision_dict:
        print("❌ No skill selected by judge.")
        return

    # Handle flat dictionary (single skill) case
    # If the values are not dictionaries, we assume it's a single skill dict
    is_flat = False
    if decision_dict:
        first_val = next(iter(decision_dict.values()))
        if not isinstance(first_val, dict):
            is_flat = True
    
    if is_flat:
        # Normalize to expected structure: {Name: DetailsDict}
        name = decision_dict.get("Skill Name", "Unknown Skill")
        decision_dict = {name: decision_dict}

    for name, details in decision_dict.items():
        title = f"Decision: {name}"
        content = []
        if is_mutation:
            content.append(f"Mutation Name: {details.get('Mutation Name', 'N/A')}")
        content.append(f"Description: {details.get('Skill Description', details.get('Mutation Description', 'N/A'))}")
        
        print_formatted_block(title, "\n".join(content), color_code="\033[92m") # Green

def print_skill_performance(skill_performance):
    """Pretty prints the skill performance dictionary as a formatted table."""
    color = "\033[96m"  # Cyan
    reset = "\033[0m"
    width = 80
    separator = f"{color}{'─' * width}{reset}"

    print(f"\n{separator}")
    print(f"{color}{' SKILL PERFORMANCE '.center(width, '─')}{reset}")
    print(separator)

    if not skill_performance:
        print(f"{color}  No skill performance data available.{reset}")
        print(separator)
        return

    # Header
    print(f"{color}  {'Skill Name':<45} {'Success Rate':>15}{reset}")
    print(f"{color}  {'─' * 45} {'─' * 15}{reset}")

    for name, rate in sorted(skill_performance.items(), key=lambda x: x[1], reverse=True):
        if rate is not None:
            bar_len = int(rate * 20)
            bar = "█" * bar_len + "░" * (20 - bar_len)
            print(f"{color}  {name:<45} {rate:>6.1%}  {bar}{reset}")
        else:
            print(f"{color}  {name:<45} {'N/A':>6}{reset}")

    print(separator)

def print_syntax_error(skill_name, error_message):
    """Pretty prints a syntax error for a failed skill."""
    print_formatted_block(
        f"⚠ Syntax Error: {skill_name}",
        error_message,
        color_code="\033[91m"  # Red
    )
