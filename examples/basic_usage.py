"""
typeshock -- Example Usage
===========================

This example shows how to use TypeShock to generate structured output
from a HuggingFace model that conforms to a TypeScript interface.

Requirements:
    pip install typeshock transformers torch accelerate

Author: Gustavo Flores (shellshock9001)
"""

from transformers import AutoModelForCausalLM, AutoTokenizer
from typeshock import TypeShock
from typeshock.format import print_highlighted


def main():
    # 1. Load a model (any HuggingFace causal LM works)
    print("Loading model...")
    model_name = "microsoft/phi-2"  # Small but capable
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        torch_dtype="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # 2. Define your schema as a TypeScript interface
    #    This is what makes typeshock different from jsonformer --
    #    you think in TypeScript, not JSON Schema
    typescript_schema = """
        interface JobCandidate {
            name: string;
            title: string;
            yearsExperience: number;
            skills: string[];
            currentlyEmployed: boolean;
            preferredRole: "backend" | "frontend" | "fullstack" | "ml-engineer";
            education: {
                degree: string;
                university: string;
                year: number;
            };
            openToRelocation?: boolean;
        }
    """

    # 3. Create a TypeShock instance
    ts = TypeShock(
        model=model,
        tokenizer=tokenizer,
        typescript_schema=typescript_schema,
        prompt="Generate a profile for a senior ML engineer who specializes in LLM infrastructure",
        debug=True,  # Show colored generation progress
        max_string_token_length=15,  # Allow longer strings
        temperature=0.7,
    )

    # 4. Generate!
    print("\nGenerating structured output...\n")
    result = ts()

    # 5. Display with syntax highlighting
    print("\n--- Generated Output ---\n")
    print_highlighted(result)

    # The result is guaranteed to match the TypeScript interface:
    # - name: string (not null, not a number)
    # - skills: string[] (not a single string, not an object)
    # - preferredRole: one of the 4 allowed values (not "data-scientist")
    # - education: nested object with exact fields
    # - openToRelocation: may be absent (optional field)

    print(f"\n--- TypeShock Instance ---\n{ts}")


if __name__ == "__main__":
    main()
