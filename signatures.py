import dspy

class SarcasmAnalysis(dspy.Signature):
    """
    Analyze the text for sarcasm and provide a polite, literal translation.
    """
    # The input field
    comment = dspy.InputField(desc="The raw user comment or text")
    
    # The output fields
    is_sarcastic = dspy.OutputField(desc="True or False, is the comment sarcastic?")
    polite_translation = dspy.OutputField(desc="A professional, non-sarcastic version of the message")
