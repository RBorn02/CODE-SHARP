"""Parsing of FM responses (skill proposals, mutations, skill classes, judge decisions) and archive formatting for prompts."""
import json
import re
from typing import Dict

def _clean_skill_code(source_code: str) -> str:
    """Remove residual JSON escape sequences that survive json.loads."""
    source_code = source_code.replace('\\"', '"')
    source_code = source_code.replace('\\\\', '\\')
    # Strip markdown code fences that LLMs sometimes wrap the code in
    source_code = re.sub(r'^```(?:python)?\n?', '', source_code.strip())
    source_code = re.sub(r'\n?```$', '', source_code)
    return source_code.strip()


def _strip_json_line_comment(line: str) -> str:
    """Remove a trailing # comment from a JSON line, but only if # is outside a string."""
    in_string = False
    escape = False
    for i, ch in enumerate(line):
        if escape:
            escape = False
            continue
        if ch == '\\' and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
        elif ch == '#' and not in_string:
            return line[:i].rstrip()
    return line


def _replace_python_literals_outside_strings(text: str) -> str:
    """Replace Python literals True/False/None with JSON equivalents only outside quoted strings."""
    replacements = [('True', 'true'), ('False', 'false'), ('None', 'null')]
    result = []
    i = 0
    in_string = False
    escape = False

    while i < len(text):
        ch = text[i]

        if escape:
            result.append(ch)
            escape = False
            i += 1
            continue

        if ch == '\\' and in_string:
            result.append(ch)
            escape = True
            i += 1
            continue

        if ch == '"':
            in_string = not in_string
            result.append(ch)
            i += 1
            continue

        if not in_string:
            replaced = False
            for py_lit, json_lit in replacements:
                end = i + len(py_lit)
                if text[i:end] == py_lit:
                    before_ok = i == 0 or not (text[i - 1].isalnum() or text[i - 1] == '_')
                    after_ok = end >= len(text) or not (text[end].isalnum() or text[end] == '_')
                    if before_ok and after_ok:
                        result.append(json_lit)
                        i = end
                        replaced = True
                        break
            if not replaced:
                result.append(ch)
                i += 1
        else:
            result.append(ch)
            i += 1

    return ''.join(result)


def _preprocess_json_block(text: str) -> str:
    """Clean common LLM output artifacts before JSON parsing.

    Handles:
    - Inline # comments (invalid in JSON)
    - Template placeholders like ....} left by the prompt example
    - Python literals True/False/None → JSON true/false/null (only outside string values)
    - Trailing commas before ] or }
    """
    lines = [_strip_json_line_comment(line) for line in text.splitlines()]
    text = "\n".join(lines)

    # Replace template placeholder ....} at end of a value
    text = re.sub(r'\.{2,}(\s*[}\]])', r'null\1', text)
    # Replace ....  (trailing, no closing brace on same line) with null
    text = re.sub(r':\s*\.{2,}\s*$', ': null', text, flags=re.MULTILINE)

    # Python literals → JSON (only outside quoted strings to preserve Python code in skill functions)
    text = _replace_python_literals_outside_strings(text)

    # Trailing commas before } or ]
    text = re.sub(r',\s*(}|\])', r'\1', text)

    return text


def _extract_fields_regex(block_text: str, fields: list) -> dict:
    """Last-resort field extraction using regex when JSON parsing fails.

    Handles simple string fields only. Values may be quoted or unquoted.
    """
    result = {}
    for field in fields:
        m = re.search(
            r'"' + re.escape(field) + r'"\s*:\s*"((?:[^"\\]|\\.)*)"',
            block_text,
            re.DOTALL,
        )
        if m:
            result[field] = m.group(1)
    return result


def extract_skill_proposal(response_text: str) -> list[dict]:
    """
    Extracts and parses all skill proposal blocks from an LLM
    response that match the </proposal_start>...</proposal_end> format.

    This function finds all text blocks wrapped in the tags, 
    assumes the content is a "brace-less" JSON object, wraps it 
    in braces, and then parses it as JSON.

    Args:
        response_text: The full text output from the LLM.

    Returns:
        A list of successfully parsed skill proposal dictionaries.
    """
    proposals = []
    
    # 1. Isolate the main content after any <think> tags
    search_area = response_text.split("</think>")[-1]
    
    # 2. Keys every proposal must contain
    required_keys = {
        "Skill Name", 
        "Skill Type", 
        "Skill Description", 
        "Assigned Reward",
        "Success Condition",
        "Starting Conditions"
    }
    
    # 3. Find all blocks between the start and end tags
    # re.DOTALL makes '.' match newlines
    found_blocks = re.findall(r"<proposal_start>(.*?)<proposal_end>", search_area, re.DOTALL)
    
    if not found_blocks:
        print("Warning: No </proposal_start>...</proposal_end> blocks found.")
        return []
        
    # 4. Iterate over each found block, add braces, and parse
    for i, raw_content in enumerate(found_blocks):

        # Skip trivially short blocks (spurious regex matches like "{and}")
        stripped = raw_content.strip()
        if len(stripped) < 20:
            continue

        # 5. Pre-process to fix common LLM formatting issues
        stripped = _preprocess_json_block(stripped)

        # 6. Add the braces to form a JSON string, unless the LLM already included them
        if stripped.startswith('{') and stripped.endswith('}'):
            json_string = stripped
        else:
            json_string = "{" + stripped + "}"

        # 7. Attempt to parse the block
        try:
            data = json.loads(json_string)

            # 8. Validate the structure
            if isinstance(data, dict) and all(key in data for key in required_keys):
                proposals.append(data)
            else:
                missing = required_keys - set(data.keys()) if isinstance(data, dict) else required_keys
                print(f"Warning: Found block {i+1} and parsed as JSON, but missing keys: {missing}")

        except json.JSONDecodeError as e:
            # This block wasn't valid JSON, even after adding braces.
            print(f"Warning: Found block {i+1} but failed to parse as JSON. Error: {e}")
            print(f"--- Failing block content (after adding braces): ---\n{json_string}\n---")
            continue
            
    if not proposals:
        return {}
        
    return proposals[0]  # the prompt asks for exactly one proposal per response

def extract_judge_decision(response_text: str):
    """
    Extracts the Skill Novelty Judge's final decision(s) from an LLM response.

    Each chosen skill is emitted in its own <decision_start>...<decision_end>
    block using the same brace-less, tag-delimited key-value format as skill
    proposals (one block per selected skill, at most two). This mirrors
    extract_skill_proposal and replaces the nested JSON-array format that made
    the reasoning model loop.

    For backward compatibility, a block whose content is a JSON array of
    decision objects (the older format)
    is also parsed.

    Args:
        response_text: The full text output from the LLM.

    Returns:
        - A list of decision dicts if one or more skills are selected, e.g.
          [{"Skill Name": "...", "Proposal Index": "...", "Decision Reason": "..."}]
        - {"Decision": "Skill did not pass judgement"} if the batch is rejected.
        - None if no valid decision block is found.
    """

    # 1. Isolate the main content after any <think> tags
    search_area = response_text.split("</think>")[-1].strip()

    # 2. Check for the simple rejection string first
    # We use 'in' to be robust to potential minor whitespace or punctuation
    if "Skill did not pass judgement" in search_area:
        return {"Decision": "Skill did not pass judgement"}

    # 3. Find every decision block (new format emits one block per selected skill)
    found_blocks = re.findall(r"<decision_start>(.*?)<decision_end>", search_area, re.DOTALL)

    if not found_blocks:
        print("Warning: Could not find any <decision_start>...<decision_end> block.")
        print(f"--- Raw judge output (post-</think>): ---\n{search_area}\n---------------------------")
        return None

    # "Skill Name" (new format) and "Skill Names" (legacy) are both accepted.
    keep_keys = {"Skill Name", "Skill Names", "Proposal Index", "Decision Reason"}

    def _is_valid(item):
        return (
            isinstance(item, dict)
            and "Proposal Index" in item
            and "Decision Reason" in item
            and ("Skill Name" in item or "Skill Names" in item)
        )

    decisions = []
    for i, raw_content in enumerate(found_blocks):
        stripped = raw_content.strip()
        if len(stripped) < 20:
            continue

        stripped = _preprocess_json_block(stripped)

        # Decide format from the first meaningful character: an array (legacy)
        # vs. a brace-less flat key-value block (new format). Stripping a leading
        # '{' also handles the legacy "{[ ... ]}" stray-brace variant.
        core = stripped.lstrip("{").strip()
        if core.startswith("["):
            arr_match = re.search(r"\[[\s\S]*\]", stripped)
            try:
                data = json.loads(arr_match.group(0))
                parsed_items = data if isinstance(data, list) else [data]
            except (json.JSONDecodeError, AttributeError) as e:
                print(f"Warning: Found decision block {i+1} (array) but failed to parse. Error: {e}")
                print(f"--- Failing block content: ---\n{stripped}\n---")
                continue
        else:
            json_string = stripped if (stripped.startswith('{') and stripped.endswith('}')) else "{" + stripped + "}"
            try:
                parsed_items = [json.loads(json_string)]
            except json.JSONDecodeError as e:
                print(f"Warning: Found decision block {i+1} but failed to parse as JSON. Error: {e}")
                print(f"--- Failing block content: ---\n{json_string}\n---")
                continue

        for item in parsed_items:
            if _is_valid(item):
                # Values are stringified ("Proposal Index" may be parsed as int).
                decisions.append({str(k): str(v) for k, v in item.items() if k in keep_keys})
            else:
                print(f"Warning: Skipping invalid decision item in block {i+1}: {item}")

    if not decisions:
        print("Warning: No valid decision objects found.")
        print(f"--- Raw judge output (post-</think>): ---\n{search_area}\n---------------------------")
        return None

    return decisions

def extract_skill_functions(response_text: str) -> Dict[str, str]:
    """
    Extracts JAX skill functions from the LLM's </start_proposal>...</end_proposal> format.
    
    This function finds all text blocks wrapped in the tags, 
    assumes the content is a "brace-less" JSON object, wraps it 
    in braces, and then parses it to find the skill name and function code.

    Args:
        response_text: The LLM response containing one or more skill proposals.
        
    Returns:
        Dictionary with skill names as keys and the skill function code (as a string) as values.
    """
    skill_functions = {}
    
    # 1. Isolate the main content after any <think> tags
    search_area = response_text.split("</think>")[-1]
    
    # 2. Define the keys we need to extract from each block
    required_keys = {"Skill Name", "Skill Function"}
    
    # 3. Find all blocks between the start and end tags
    # re.DOTALL makes '.' match newlines
    found_blocks = re.findall(r"<start_proposal>(.*?)<end_proposal>", search_area, re.DOTALL)
    
    if not found_blocks:
        print("Warning: No <start_proposal>...<end_proposal> blocks found.")
        return {}
        
    # 4. Iterate over each found block, add braces, and parse
    for i, raw_content in enumerate(found_blocks):

        # Skip trivially short blocks (spurious regex matches)
        stripped = raw_content.strip()
        if len(stripped) < 20:
            continue

        skill_name = None
        skill_code = None

        # 5. Try JSON parsing first (with LLM artifact preprocessing)
        preprocessed = _preprocess_json_block(stripped)
        if preprocessed.startswith('{') and preprocessed.endswith('}'):
            json_string = preprocessed
        else:
            json_string = "{" + preprocessed + "}"

        try:
            data = json.loads(json_string)
            if isinstance(data, dict) and all(key in data for key in required_keys):
                skill_name = data["Skill Name"]
                skill_code = _clean_skill_code(data["Skill Function"].strip())
            else:
                print(f"Warning: Block {i+1} parsed as JSON but missing required keys; trying regex fallback.")
        except json.JSONDecodeError:
            pass  # Fall through to regex extraction

        # 6. Regex fallback: extract Skill Name + Python class directly from raw text
        if skill_name is None or skill_code is None:
            simple_fields = _extract_fields_regex(stripped, ["Skill Name", "Skill Index"])
            skill_name = simple_fields.get("Skill Name")

            # Look for an actual Python class definition in the block
            class_match = re.search(r'(class\s+\w.*)', stripped, re.DOTALL)
            if class_match:
                raw_code = class_match.group(1)
                # Trim anything after the last meaningful line (e.g. trailing quotes/braces)
                raw_code = re.sub(r'[\'"}\s]+$', '', raw_code)
                skill_code = raw_code.strip()
            else:
                # Last resort: try to extract Skill Function as a string value
                func_fields = _extract_fields_regex(stripped, ["Skill Function"])
                if "Skill Function" in func_fields:
                    skill_code = _clean_skill_code(func_fields["Skill Function"])

        if skill_name and skill_code:
            skill_code = re.sub(r'class\s+\w+', f'class {skill_name}', skill_code, count=1)
            skill_functions[skill_name] = skill_code
        else:
            print(f"Warning: Found block {i+1} but failed to extract skill name or code.")
            print(f"--- Failing block content: ---\n{stripped[:500]}\n---")

    return skill_functions

def format_skill_repertoire(skills_dict):
    """Format the skills dictionary into a readable string for the next iteration"""
    if not skills_dict:
        return "The agent currently possesses no skills in its repertoire"
    
    formatted_skills = []
    for skill_name, skill_code in skills_dict.items():
        # skill_code is the skill's full Python class source
        formatted_skills.append(f"**{skill_name}**:\n```python\n{skill_code}\n```")
    
    return "\n\n".join(formatted_skills)

def format_skill_repertoire_dict(skills_dict):
    """Format the skills dictionary into a readable string for the next iteration"""
    if not skills_dict:
        return "The agent currently possesses no skills in its repertoire"
    
    formatted_skills = []
    for skill_name, skill_code in skills_dict.items():
        # here the values are the skills' proposal dicts
        formatted_skills.append(f"**{skill_name}**:\n{skill_code}")
    
    return "\n\n".join(formatted_skills)

def load_heuristics(content):
    """
    Reads JSON-formatted heuristics with 'Crossover' and 'Efficiency' entries,
    randomly selects one, and returns its name and description.

    :param content: JSON string containing the heuristic definitions.
    :return: A dict with 'name' and 'description' of the randomly sampled heuristic.
    """
    try:
        data = json.loads(content)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON content: {e}")

    heuristics = {}
    for name, description in data.items():
        heuristics[name] = {
            'name': name,
            'description': description.strip() if isinstance(description, str) else json.dumps(description)
        }

    if not heuristics:
        raise ValueError("No heuristics found in the JSON.")

    # Randomly select one heuristic
    return heuristics

def extract_mutation_proposal(response_text: str) -> Dict:
    """
    Extracts and parses a mutation proposal from an LLM response.
    
    Args:
        response_text: The full text output from the LLM.
        
    Returns:
        A dictionary containing the parsed mutation proposal.
    """
    # 1. Isolate the main content after any <think> tags
    search_area = response_text.split("</think>")[-1]
    
    # 2. Define required keys
    required_keys = {
        "Skill Name",
        "Mutation Name", 
        "Skill Index",
        "Mutation Index",
        "Skill Description",
        "Mutation Description",
        "Assigned Reward",
        "Success Condition",
        "Mutation Starting Conditions"
    }
    
    # 3. Find block between tags
    match = re.search(r"</mutation_start>(.*?)</mutation_end>", search_area, re.DOTALL)
    
    if not match:
        print("Warning: No </mutation_start>...</mutation_end> block found.")
        return {}
        
    raw_content = match.group(1).strip()
    json_string = "{" + raw_content + "}"
    
    try:
        # Clean up potential trailing commas
        cleaned_block = re.sub(r",\s*(}(?:\s*,)?|\])", r"\1", json_string)
        data = json.loads(cleaned_block)
        
        if isinstance(data, dict):
            # Check for missing keys and fail if any are missing
            missing_keys = required_keys - set(data.keys())
            if missing_keys:
                print(f"Warning: Mutation proposal missing keys: {missing_keys}. Discarding proposal.")
                return {}
            return data
            
    except json.JSONDecodeError as e:
        print(f"Warning: Failed to parse mutation proposal as JSON. Error: {e}")
        print(f"--- Failing block content: ---\n{json_string}\n---")
        
    return {}