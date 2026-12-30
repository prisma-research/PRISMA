"""
Convert GRPO training data from single 'prompt' field to 2-turn 'messages' format.
Applies v1-v5 prompt templates with different reasoning requirements.

Adapted from the CRAFT message converter.
"""

import json
import sys
import os
from pathlib import Path

# Add Prisma to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


# ============================================================================
# PROMPT TEMPLATES
# ============================================================================

def get_system_prompt_v1():
    """v1: <plan> → <gold_docs> → <reason> → <answer>"""
    return """A conversation between User and Assistant.
The User asks a question and supplies several numbered documents.
The Assistant should answer the question using these documents as evidence.

User's input always has this form:

<query>
[The question to answer]
</query>

<docs>
[Numbered documents]
</docs>

Here, <docs> contains documents labeled with numbers (1., 2., 3., ...).

The Assistant's reply is divided into exactly four tagged parts in this order:

<plan>
[Break the query into 2–5 ordered subquestions that, when answered in turn,
lead to the final answer. Each subquestion should be clear and may refer to
earlier answers as [Answer1], [Answer2], etc. Do not mention any documents here.

Example for the query:
"What major department store operates in the city where the creator of The Vegetative Sculpture I died?":

Subquestion1: Who created The Vegetative Sculpture I?

Subquestion2: In which city did [Answer1] die?

Subquestion3: What major department store operates in [Answer2]?
]
</plan>

<gold_docs>
[Write a single list of the document numbers that actually help answer the query,
in square brackets, e.g. [1,3,5]. Do not include any words or explanation.]
</gold_docs>

<reason>
[Use only the documents listed in <gold_docs> to follow the plan and justify the answer.
Combine information from these <gold_docs> to answer each subquestion in order.
For every important statement, point to the supporting documents by number,
for example: "docs [2,3] indicate Subquestion1 that ..., doc [3] confirms Subquestion2 that ...".]
</reason>

<answer>
[Give only a short phrase or a single word that directly answers the query.
Do not repeat the reasoning or add any explanation.]
</answer>"""


def get_system_prompt_v2():
    """v2: <gold_docs> → <reason> → <answer>"""
    return """A conversation between User and Assistant.
The User asks a question and supplies several numbered documents.
The Assistant should answer the question using these documents as evidence.

User's input always has this form:

<query>
[The question to answer]
</query>

<docs>
[Numbered documents]
</docs>

Here, <docs> contains documents labeled with numbers (1., 2., 3., ...).

The Assistant's reply is divided into exactly three tagged parts in this order:

<gold_docs>
[Write a single list of the document numbers that actually help answer the query,
in square brackets, e.g. [1,3,5]. Do not include any words or explanation.]
</gold_docs>

<reason>
[Use only the documents listed in <gold_docs> to justify the answer.
For every important statement, point to the supporting documents by number,
for example: "docs [2,3] indicate that ..., doc [3] confirms that ...".]
</reason>

<answer>
[Give only a short phrase or a single word that directly answers the query.
Do not repeat the reasoning or add any explanation.]
</answer>"""


def get_system_prompt_v3():
    """v3: <plan> → <reason> → <answer>"""
    return """A conversation between User and Assistant.
The User asks a question and supplies several numbered documents.
The Assistant should answer the question using these documents as evidence.

User's input always has this form:

<query>
[The question to answer]
</query>

<docs>
[Numbered documents]
</docs>

Here, <docs> contains documents labeled with numbers (1., 2., 3., ...).

The Assistant's reply is divided into exactly three tagged parts in this order:

<plan>
[Break the query into 2–5 ordered subquestions that, when answered in turn,
lead to the final answer. Each subquestion should be clear and may refer to
earlier answers as [Answer1], [Answer2], etc. Do not mention any documents here.

Example for the query:
"What major department store operates in the city where the creator of The Vegetative Sculpture I died?":

Subquestion1: Who created The Vegetative Sculpture I?

Subquestion2: In which city did [Answer1] die?

Subquestion3: What major department store operates in [Answer2]?
]
</plan>

<reason>
[Combine information from these <docs> to answer each subquestion in order.
For every important statement, point to the supporting documents by number,
for example: "docs [2,3] indicate Subquestion1 that ..., doc [3] confirms Subquestion2 that ...".]
</reason>

<answer>
[Give only a short phrase or a single word that directly answers the query.
Do not repeat the reasoning or add any explanation.]
</answer>"""


def get_system_prompt_v4():
    """v4: <reason> → <answer>"""
    return """A conversation between User and Assistant.
The User asks a question and supplies several numbered documents.
The Assistant should answer the question using these documents as evidence.

User's input always has this form:

<query>
[The question to answer]
</query>

<docs>
[Numbered documents]
</docs>

Here, <docs> contains documents labeled with numbers (1., 2., 3., ...).

The Assistant's reply is divided into exactly two tagged parts in this order:

<reason>
[Combine information from these <docs> to justify the answer.
For every important statement, point to the supporting documents by number,
for example: "docs [2,3] indicate that ..., doc [3] confirms that ...".]
</reason>

<answer>
[Give only a short phrase or a single word that directly answers the query.
Do not repeat the reasoning or add any explanation.]
</answer>"""


def get_system_prompt_v5():
    """v5: <answer> only"""
    return """A conversation between User and Assistant.
The User asks a question and supplies several numbered documents.
The Assistant should answer the question using these documents as evidence.

User's input always has this form:

<query>
[The question to answer]
</query>

<docs>
[Numbered documents]
</docs>

Here, <docs> contains documents labeled with numbers (1., 2., 3., ...).

The Assistant's reply must contain exactly one tagged part:

<answer>
[Give only a short phrase or a single word that directly answers the query.
Do not show any reasoning or explanation.]
</answer>"""


# Template mapping
SYSTEM_PROMPTS = {
    'v1': get_system_prompt_v1,
    'v2': get_system_prompt_v2,
    'v3': get_system_prompt_v3,
    'v4': get_system_prompt_v4,
    'v5': get_system_prompt_v5,
}


# ============================================================================
# CONVERSION FUNCTIONS
# ============================================================================

def extract_user_content(original_prompt):
    """
    Extract the user content (<query> and <docs>) from the original prompt.
    Handles both single-turn prompt format and finds the actual user input.
    """
    # Find **User**: marker
    user_marker = "**User**:"
    user_start = original_prompt.find(user_marker)

    if user_start != -1:
        # Extract everything after **User**:
        user_content = original_prompt[user_start + len(user_marker):].strip()
        return user_content
    else:
        # Fallback: try to extract <query> and <docs> directly
        query_start = original_prompt.find('<query>')
        if query_start != -1:
            # Find the last occurrence of <query> (the actual user input)
            last_query_start = original_prompt.rfind('<query>')
            user_content = original_prompt[last_query_start:].strip()
            return user_content
        else:
            raise ValueError("Could not find user content in prompt")


def convert_to_messages_format(input_file, output_file, version):
    """
    Convert data from single 'prompt' field to 2-turn 'messages' format.

    Args:
        input_file: Path to input JSONL file (with 'prompt' field)
        output_file: Path to output JSONL file (with 'messages' field)
        version: Version identifier ('v1', 'v2', 'v3', 'v4', 'v5')
    """
    if version not in SYSTEM_PROMPTS:
        raise ValueError(f"Unknown version: {version}. Must be one of {list(SYSTEM_PROMPTS.keys())}")

    system_prompt = SYSTEM_PROMPTS[version]()

    print(f"\n{'='*80}")
    print(f"Converting {input_file}")
    print(f"Version: {version}")
    print(f"Output: {output_file}")
    print(f"{'='*80}\n")

    count = 0
    converted_count = 0
    error_count = 0

    with open(input_file, 'r', encoding='utf-8') as f_in, \
         open(output_file, 'w', encoding='utf-8') as f_out:

        for line in f_in:
            count += 1
            try:
                data = json.loads(line.strip())

                # Extract user content from original prompt
                if 'prompt' in data:
                    original_prompt = data['prompt'][0]['content']
                    user_content = extract_user_content(original_prompt)

                    # Create new messages format
                    new_data = {
                        'messages': [
                            {'role': 'system', 'content': system_prompt},
                            {'role': 'user', 'content': user_content}
                        ],
                        'answers': data['answers'],
                        'supporting_ids': data['supporting_ids'],
                        'name': data['name'],
                        'id': data['id']
                    }

                    # Add optional fields if present
                    if 'question_type' in data:
                        new_data['question_type'] = data['question_type']
                    if 'supporting_facts' in data:
                        new_data['supporting_facts'] = data['supporting_facts']

                    f_out.write(json.dumps(new_data, ensure_ascii=False) + '\n')
                    converted_count += 1

                else:
                    # Legacy v1-v5 templates use <query>/<docs> for the same inputs.
                    data['messages'][0]['content'] = system_prompt
                    content = data['messages'][1]['content']
                    for src, dst in [('question', 'query'), ('documents', 'docs')]:
                        content = content.replace(f'<{src}>', f'<{dst}>')
                        content = content.replace(f'</{src}>', f'</{dst}>')
                    data['messages'][1]['content'] = content
                    f_out.write(json.dumps(data, ensure_ascii=False) + '\n')
                    converted_count += 1

                if count % 1000 == 0:
                    print(f"Processed {count} samples... (converted: {converted_count}, errors: {error_count})")

            except Exception as e:
                error_count += 1
                print(f"Error processing line {count}: {e}")
                continue

    print(f"\n{'='*80}")
    print(f"Conversion complete!")
    print(f"Total processed: {count}")
    print(f"Successfully converted: {converted_count}")
    if error_count:
        raise ValueError(f"Could not convert {error_count} records")
    print(f"Output saved to: {output_file}")
    print(f"{'='*80}\n")


# ============================================================================
# MAIN
# ============================================================================

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description='Convert GRPO data to 2-turn messages format with version-specific prompts'
    )
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Input JSONL file path'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='data/data_train/grpo',
        help='Output directory (default: data/data_train/grpo)'
    )
    parser.add_argument(
        '--output-name',
        type=str,
        default='grpo_25000',
        help='Output file base name (default: grpo_25000)'
    )
    parser.add_argument(
        '--versions',
        nargs='+',
        default=['v1', 'v2', 'v3', 'v4', 'v5'],
        choices=['v1', 'v2', 'v3', 'v4', 'v5'],
        help='Versions to generate (default: all)'
    )

    args = parser.parse_args()

    # Get script directory and data root
    script_dir = Path(__file__).parent
    repo_root = script_dir.parent.parent

    # Resolve paths
    input_file = Path(args.input)
    if not input_file.is_absolute():
        input_file = repo_root / input_file

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = repo_root / output_dir

    output_dir.mkdir(parents=True, exist_ok=True)

    # Convert for each version
    for version in args.versions:
        output_file = output_dir / f"{args.output_name}_{version}_messages.jsonl"
        convert_to_messages_format(str(input_file), str(output_file), version)

    print("\n" + "="*80)
    print("All conversions complete!")
    print("="*80)


if __name__ == '__main__':
    main()
