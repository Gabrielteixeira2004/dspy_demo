import dspy
from dspy.teleprompt import BootstrapFewShot
from utils import authenticate_load_env
from signatures import SarcasmAnalysis
from toolbox import AI_Toolbox

# 1. Load environment variables
authenticate_load_env()

# 2. Configure the Language Model
# We remove restrictions so the reasoning model can work effectively.
lm = dspy.LM(
    model="openai/gpt-5.1",
    reasoning_effort="medium",  # The specific reasoning parameter
    temperature=None,           # Reasoning models often enforce specific temps or require None
    max_tokens=None             # We allow the model to determine the token limit (or use defaults)
)

# 3. Set this LM as the global default
dspy.configure(lm=lm)

print("Signature defined and imported.")

# 4. Create the Few-Shot Examples (The Training Data)
trainset = [
    dspy.Example(
        comment="Oh, wow, a flat tire. Just what I needed to make my Monday perfect.",
        is_sarcastic="True",
        polite_translation="I am frustrated that I have a flat tire on a Monday."
    ).with_inputs("comment"),

    dspy.Example(
        comment="The documentation is clearly written and very helpful.",
        is_sarcastic="False",
        polite_translation="The documentation is clearly written and very helpful."
    ).with_inputs("comment"),

    dspy.Example(
        comment="Yeah, right. As if I have time to finish three projects by tomorrow.",
        is_sarcastic="True",
        polite_translation="I do not have enough time to complete three projects by tomorrow."
    ).with_inputs("comment")
]

print(f"Created {len(trainset)} training examples.")

# 5. Define the Metric
# This validates the model's predictions against the ground truth.
def simple_metric(example, prediction, trace=None):
    # Check if the sarcasm boolean matches the ground truth
    return example.is_sarcastic == prediction.is_sarcastic

# 6. Initialize the Optimizer
# max_bootstrapped_demos=3 means it will generate reasoning for up to 3 examples.
optimizer = BootstrapFewShot(metric=simple_metric, max_bootstrapped_demos=3)

# 7. Compile ("Train") the Program
# We wrap our Signature in a ChainOfThought module.
print("Compiling... (This might take a moment as the model processes)")

compiled_program = optimizer.compile(
    dspy.ChainOfThought(SarcasmAnalysis), 
    trainset=trainset
)

print("Compilation complete! We now have an optimized program.")

# 8. Run the Compiled Program
test_input = "Great job breaking the production build five minutes before the weekend."

print("\n--- TEST DRIVE ---")
print(f"Input: {test_input}")

# Execute the compiled program
prediction = compiled_program(comment=test_input)

# Display results
print(f"Is Sarcastic?: {prediction.is_sarcastic}")
print(f"Polite Translation: {prediction.polite_translation}")

if hasattr(prediction, 'reasoning'):
    print(f"Reasoning: {prediction.reasoning}")


# --- SAVING THE MODEL ---
# Saves the "demonstrations" (few-shot examples) to a JSON file.
file_path = "sarcasm_detector_v1.json"
compiled_program.save(file_path)
print(f"\nModel saved to {file_path}")

# --- LOADING THE MODEL (Simulation) ---
# Simulate a fresh start by creating a new instance and loading weights.
loaded_program = dspy.ChainOfThought(SarcasmAnalysis)
loaded_program.load(file_path)
print("Model loaded from disk.")

# --- INSPECTING THE PROMPT ---
# Inspect the actual text sent to the model.
print("\n--- UNDER THE HOOD: THE PROMPT ---")
lm.inspect_history(n=1)

# --- TOOLBOX USAGE ---
my_toolbox = AI_Toolbox()

# Example: Compile/optimize each tool separately if needed
# optimizer.compile(student=my_toolbox.sarcasm_tool, ...)
# optimizer.compile(student=my_toolbox.code_tool, ...)

# Save all tools into a single JSON file.
my_toolbox.save("my_toolbox.json")
print("Saved all toolbox tools into one single JSON file.")