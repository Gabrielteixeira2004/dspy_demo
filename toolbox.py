import dspy
from signatures import SarcasmAnalysis

class AI_Toolbox(dspy.Module):
    def __init__(self):
        super().__init__()
        # Tool 1: Sarcasm Analysis Module
        self.sarcasm_tool = dspy.ChainOfThought(SarcasmAnalysis)
        
        # Tool 2: Code Correction Module
        self.code_tool = dspy.ChainOfThought("buggy_code -> fixed_code") 
        # Note: Shorthand string used for simple signatures

    # Method for Tool 1
    def check_sarcasm(self, text):
        return self.sarcasm_tool(comment=text)

    # Method for Tool 2
    def fix_my_code(self, code_snippet):
        return self.code_tool(buggy_code=code_snippet)
