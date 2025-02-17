import re
import os
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = os.environ.get("BASE_MODEL", "unieai/aqua-si-base")

base_model = AutoModelForCausalLM.from_pretrained(model_name).to("cuda")

def parse_messages(conversation_text):
    # Define the regex pattern for a valid message block.
    # It captures the role (system, user, or assistant) and the associated message.
    pattern = re.compile(
        r'<\|im_start\|>(system|user|assistant)\n(.*?)<\|im_end\|>',
        re.DOTALL
    )

    messages = []
    matched_positions = []

    # Iterate over all matches in the text
    for match in pattern.finditer(conversation_text):
        role = match.group(1)
        message = match.group(2).strip()
        start, end = match.span()
        matched_positions.append((start, end))
        messages.append({
            "role": role,
            "message": message
        })

    # Validate that the entire conversation text was covered by the regex matches.
    # This helps detect any text that doesn't conform to the expected pattern.
    last_end = 0
    for start, end in sorted(matched_positions):
        if start > last_end:
            print("Invalid output detected: unexpected text between messages.")
            return []
        last_end = end
    if last_end < len(conversation_text):
        print("Invalid output detected: unexpected text at the end of the conversation.")
        return []

    return messages

def extract_content_with_end_legacy(text):
    pattern = r"<\|im_start\|>assistant\n(.*?)<\|im_end\|>\n"
    match = re.search(pattern, text, re.DOTALL)
    return match.group(1) if match else ""

def extract_content_without_end_legacy(text):
    pattern = r"<\|im_start\|>assistant\n(.*)"
    match = re.search(pattern, text, re.DOTALL)
    return match.group(1) if match else ""

def compute_score(model_output, ref_answer, method='strict', format_score=0., score=1.):
    """The scoring function for Self-Identtiy.

    TODO: complete the docstring
    Reference: 

    Args:
        model_output: the model output
        ref_answer: the reference answer
        method: (maybe an few algorithms to compute the score)
        format_score: the score for the format
        score: the score for the correct answer
    """
