import os.path as osp
from pathlib import Path
from pydantic import BaseModel, Field
from langchain.tools import BaseTool
import subprocess
from typing import List, Optional, Callable
from hyperagent.llm_multilspy import add_num_line
from hyperagent.agents.llms import LocalLLM, AzureLLM, OpenAILLM
import os
from hyperagent.code_search import get_parser
from hyperagent.utils import find_matching_file_path
from codetext.utils import parse_code
import re

_summarizer = None
_reviewer = None


def get_summarizer():
    global _summarizer
    if _summarizer is None:
        config = {
            "system_prompt": "Describe this error message in plain text.",
            "max_tokens": 25000,
        }
        if os.environ.get("HYPERAGENT_LLM_MODEL"):
            _summarizer = OpenAILLM(
                {
                    **config,
                    "model": os.environ["HYPERAGENT_LLM_MODEL"],
                    "base_url": os.environ.get("HYPERAGENT_LLM_BASE_URL"),
                    "api_key": os.environ.get("HYPERAGENT_LLM_API_KEY", "EMPTY"),
                }
            )
        elif os.environ.get("TOGETHER_API_KEY"):
            _summarizer = LocalLLM(
                {
                    **config,
                    "model": "mistralai/Mixtral-8x7B-Instruct-v0.1",
                }
            )
        elif os.environ.get("OPENAI_API_KEY"):
            _summarizer = OpenAILLM(
                {
                    **config,
                    "model": "gpt-4o-mini",
                }
            )
        else:
            raise RuntimeError(
                "No summarizer backend is configured. Set HYPERAGENT_LLM_MODEL for a local "
                "OpenAI-compatible server such as vLLM, TOGETHER_API_KEY for Together, or "
                "OPENAI_API_KEY for OpenAI."
            )
    return _summarizer


def get_reviewer():
    global _reviewer
    if _reviewer is None:
        _reviewer = AzureLLM(
            {
                "model": "gpt-4-turbo",
                "system_prompt": "You're a software engineer working on a project, given a hint of code replacement of original file, you need to generate a block of code that can be replaced into the original. Do not generate additional line if it's unecessary to the hint. Pay attention to line number and indentation",
                "max_tokens": 10000,
            }
        )
    return _reviewer

class EditorArgs(BaseModel):
    relative_file_path: str = Field(..., description="The relative file path of the file that is need to be edited")
    start_line: int = Field(..., description="The line number to start the edit at")
    end_line: int = Field(..., description="The line number to end the edit at (inclusive)")
    patch: str = Field(..., description="""the code to replace the current selection with, make sure the code is syntactically correct, identation is correct, and the code resolved the request. Remember to add indentation to the block if the original code position is indented.
    Example: patch: "    def something(self, s):\n    # Check if something is something\n        return something" if the original code is indented with 4 spaces or "def something(self, s):\n    # Check if something is something\n        return something" if the original block is not indented. And "        def something(self, s):\n    # Check if something is something\n" if the block is idented with 8 spaces.
                       """)
    context: Optional[str] = Field(..., description="The context of why you are editing the file")

class EditorTool(BaseTool):
    name = "editor_file"
    description = """Useful when you want to edit a file inside a repo with alternative code."""
    language = ""
    args_schema = EditorArgs
    path = ""
    
    def __init__(self, path, language=None):
        super().__init__()
        self.path = path
        self.language = language
    
    def _run(self, relative_file_path: str = None, start_line:int = None, end_line: int = None, patch: str = None, context: Optional[str] = None):
        """
        Opens the specified file and returns its content.

        Args:
            relative_file_path (str): The relative path to the file.
            max_new_line (int, optional): The maximum number of lines to include in the returned content. Defaults to 500.

        Returns:
            str: The content of the file.

        """        
        if relative_file_path is None:
            return "Please specify the relative file path that you want to edit."

        abs_path = os.path.join(self.path, relative_file_path)

        if os.path.exists(abs_path):
            target_path = abs_path
        else:
            target_path = find_matching_file_path(self.path, relative_file_path)
            if target_path is None:
                target_path = abs_path
                os.makedirs(os.path.dirname(target_path) or self.path, exist_ok=True)

        if os.path.exists(target_path):
            with open(target_path, 'r', encoding='utf-8') as file:
                lines = file.readlines()
        else:
            lines = []
            
        if start_line is None or end_line is None:
            return "Please specify either start and end line"

        if len(lines) == 0 and start_line == 1 and end_line == 1:
            end_line = 0

        is_insertion = start_line == end_line + 1
        invalid_range = (
            start_line < 1
            or end_line < 0
            or start_line > len(lines) + 1
            or end_line > len(lines)
            or (start_line > end_line and not is_insertion)
        )
        if invalid_range:
            return (
                "Invalid start and end line "
                f"(start line must be in [1, {len(lines) + 1}] and end line must be in [0, {len(lines)}]), "
                "please check the line number again"
            )
        
        if patch is None:
            return "Please specify the alterative code to replace the original code"

        patch_text = patch if patch.endswith("\n") else patch + "\n"
    
        # extracted_element = code_extract(lines, start_line, end_line)
        
        
        start_index = start_line - 1
        end_index = end_line
        updated_lines = lines[:start_index] + [patch_text] + lines[end_index:]
        
        
        initial_patch_lines_region = lines[max(0, start_index-10):start_index] + [patch_text] + lines[end_index: min((end_index+10), len(lines))]
        initial_patch_block = "\n".join(initial_patch_lines_region)
        initial_patch_block = add_num_line(initial_patch_block, max(1, start_index-10)+1)
        
        original_lines_region = lines[max(0,start_index-10):min(end_index + 10, len(lines))]
        original_block = "\n".join(original_lines_region)
        original_block = add_num_line(original_block, max(0, start_index-10)+1)
        
        target_file = Path(target_path)
        patch_suffix = target_file.suffix or (".py" if self.language == "python" else "")
        patch_file_path = str(target_file.with_name(f"{target_file.stem}_patched{patch_suffix}"))
        
        # review_command = f"Context of Editing: {context}\nStart and End line of Original Target Block: {start_line}:{end_line}. Your should only edit inside this range of lines.\nFile Name: {patch_file_path}\nOriginal Target Block with Surrounding Lines:\n```python\n{original_block}\n```\n\nProposed Block:\n```python\n{initial_patch_block}\n```\n\nThink step by step, understanding the original block of code and intention of Proposed Hint Patch generate a python block that is syntactically correct, identation is correct to both harmonize the original code and satisfy the intention of the proposed hint patch. Think about indetation, intent then generate a block in ```python ``` format without line numbers inside block but with identation. Your Thought:"
        # reviewer_output = reviewer(review_command)
        # pattern = re.compile(r'```python(.*?)```', re.DOTALL)
        # reviewed_patch = pattern.search(reviewer_output)
        
        os.chdir(self.path)
        
        review_success = False
        
        # if reviewed_patch:
        #     #apply the github diff patch
        #     updated_reviewed_lines = lines[:start_index] + [reviewed_patch.group(1)] + lines[end_index:]
        #     with open(patch_file_path, "w") as file:
        #         file.writelines(updated_reviewed_lines)
        #     command_fix = f"autopep8 --in-place --aggressive {patch_file_path}"
        #     result = subprocess.run(command_fix, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
            
        #     command = f"flake8 --isolated --select=F821,F822,F831,E111,E112,E113,E999,E902 {patch_file_path}"
        #     result = subprocess.run(command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
                
        #     stderr_output = result.stderr
        #     stdout_output = result.stdout
        #     exit_code = result.returncode
        #     if exit_code == 0:
        #         with open(osp.join(self.path, relative_file_path), 'w') as file:
        #             file.writelines(updated_reviewed_lines)
        #         os.remove(patch_file_path)
        #         return f"Successfully edited the file {relative_file_path} from line {start_line} to {end_line}"
            
        # if not review_success:
        with open(patch_file_path, "w") as file:
            file.writelines(updated_lines)
        
        if self.language == "python":
        
            command_fix = f"autopep8 --in-place --aggressive {patch_file_path}"
            result = subprocess.run(command_fix, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
            
            command = f"flake8 --isolated --select=F821,F822,F831,E111,E112,E113,E999,E902 {patch_file_path}"
            result = subprocess.run(command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
                
            stderr_output = result.stderr
            stdout_output = result.stdout
            exit_code = result.returncode
        elif self.language == "java":
            exit_code = 0
        else:
            raise ValueError("Unsupported language")
            
        if exit_code == 0:
            with open(target_path, 'w', encoding='utf-8') as file:
                file.writelines(updated_lines)
            os.remove(patch_file_path)
            return f"Successfully edited the file {relative_file_path} from line {start_line} to {end_line}"
        else:
            os.remove(patch_file_path)
            return f"Error executing command. Error message: {get_summarizer()(stdout_output + stderr_output)}. Please read this error message carefully, reopen the file using open_file tool then try to fix the generated code."

class OpenFileToolForGeneratorArgs(BaseModel):
    relative_file_path: str = Field(..., description="The relative path of the file we want to open")
    keywords: List[str] = Field(..., description="The list of keywords you want to search in the file, it's should be a single word like grpc but not grpcio.grpc")
    start_line: Optional[int] = Field(..., description="The starting line number of the file we want to open")
    end_line: Optional[int] = Field(..., description="The ending line number of the file we want to open")

class OpenFileToolForGenerator(BaseTool):
    """
    Tool for opening a file inside a repository.

    Args:
        path (str): The path to the repository.
        language (str): The language of the file.

    Attributes:
        name (str): The name of the tool.
        description (str): The description of the tool.
        args_schema (class): The schema for the tool's arguments.
        path (str): The path to the repository.

    Methods:
        _run(relative_file_path: str, max_new_line: int = 500) -> str:
            Runs the tool to open the specified file.

    """

    name = "open_file"
    description = """Useful when you want to open a file inside a repo for editing. If you have a keyword in mind, you can use it to search the keyword in the file. Otherwise, you can specify the start and end line to view the content of the file. The number of lines to show is limited at 150 for example (100:250).
    """
    args_schema = OpenFileToolForGeneratorArgs
    path = ""
    language = ""
    parser: Optional[Callable] = None
    
    def __init__(self, path, language=None):
        super().__init__()
        self.path = path
        self.parser = get_parser(language)
        self.language = language
    
    def _run(self, relative_file_path: str, start_line: Optional[int] = None, end_line: Optional[int] = None, keywords: List[str] = [], preview_size: int = 10, max_num_result: int = 5):
        """
        Opens the specified file and returns its content.

        Args:
            relative_file_path (str): The relative path to the file.
            max_new_line (int, optional): The maximum number of lines to include in the returned content. Defaults to 500.

        Returns:
            str: The content of the file.

        """
        abs_path = os.path.join(self.path, relative_file_path)
        if not os.path.exists(abs_path):
            abs_path = find_matching_file_path(self.path, relative_file_path)
            if abs_path is None:
                return "File not found, please check the path again"
        
        if len(keywords) == 0 and start_line is None and end_line is None:
            return "Please specify the keyword or start and end line to view the content of the file."
        
        source = open(abs_path, "r").read()
        lines = source.split("\n")

        #TODO: heuristics to limit the number of lines to show
        import_source = add_num_line("\n".join(lines[:80]), 1)

        try:
            if start_line is not None and end_line is not None and len(keywords) == 0:
                if end_line - start_line > 90:
                    return f"The number of lines to show is limited at 90, the requested number of lines is {end_line - start_line}, please specify the start and end line again or using keyword instead. For example {start_line}:{start_line+90}"
                
                if start_line > len(lines):
                    return f"Invalid start line, the start line is greater than the total number of lines in the file, the total number of lines in the file is {len(lines)}"
                
                source = "\n".join(lines[start_line:end_line]) 
            else:
                out_str = "The content of " + relative_file_path.replace(self.path, "") + f" is: {import_source}\n"     
                line_ranges_overall = []
                for keyword in keywords:
                    returned_source = []
                    out_str += f"\nResults for keyword: {keyword}\n"           
                    # if any([keyword in line for line in lines[start_line:end_line]]) and start_line is not None and end_line is not None:
                    #     expanded_source = "\n".join(lines[start_line:end_line])
                    #     expanded_source = add_num_line(expanded_source, start_line)
                    #     returned_source.append(expanded_source)

                    line_idx = []
                    for i, line in enumerate(lines):
                        if keyword in line:
                            line_idx.append(i)
                    
                    line_idx = line_idx[:max_num_result]
                    line_ranges = [None for _ in line_idx]
                    
                    root_node = parse_code(source, self.language).root_node
                    function_list = self.parser.get_function_list(root_node)
                    class_list = self.parser.get_class_list(root_node)


                    for class_ in class_list:

                        for i, idx in enumerate(line_idx):
                            if class_.start_point[0]== idx:
                                line_ranges[i] = (class_.start_point[0], class_.end_point[0]+1)

                    for func in function_list:

                        for i, idx in enumerate(line_idx):
                            if func.start_point[0] == idx:
                                line_ranges[i] = (func.start_point[0], func.end_point[0]+1)    
                    
                    if len(line_idx) > 1:
                        # if there are more than 1 keyword found, we will not show the expanded source
                        for i in range(len(line_idx)):
                            line_ranges[i] = None

                    if len(line_idx) == 0:
                        out_str += f"No keyword found in the file, please check the keyword again or use the start and end line instead for this keyword {keyword}"
                    else:
                        for i in range(len(line_idx)):
                            if line_ranges[i] is None:
                                # keyword found not in function or class
                                expanded_source = "\n".join(lines[max(0, line_idx[i]-preview_size):min(len(lines), line_idx[i]+preview_size)])
                                expanded_source = add_num_line(expanded_source, max(1, line_idx[i]-preview_size)+1)
                                returned_source.append(expanded_source)
                            else:
                                def checkcover(target, line_ranges_lst):
                                    for _range in line_ranges_lst:
                                        if _range is None:
                                            continue
                                        if target is None:
                                            continue
                                        if _range[0] > target[0] and _range[1] < target[1]:
                                            return True
                                    return False
                                if checkcover(line_ranges[i], line_ranges_overall):
                                    continue
                                else:
                                    expanded_source = "\n".join(lines[max(0, line_ranges[i][0]):min(len(lines), line_ranges[i][1])])
                                    expanded_source = add_num_line(expanded_source, max(1, line_ranges[i][0])+1)
                                    returned_source.append(expanded_source)
                                    line_ranges_overall.append(line_ranges[i])
                        out_str += "\n--------------\n".join(returned_source)
                return out_str
        except FileNotFoundError:
            return "File not found, please check the path again"
        except TypeError:
            source = open(abs_path, "r").read()
        source = add_num_line(source, start_line)
        return "The content of " + relative_file_path.replace(self.path, "") + " is: \n" + source

if __name__ == "__main__":
    open_file_gen = OpenFileToolForGenerator(path='/datadrive5/huypn16/HyperAgent-Master/data/repos/Chart-7', language="java")
    result = open_file_gen._run(relative_file_path="src/main/java/org/jfree/data/time/TimePeriodValues.java", keywords=["class TimePeriodValues", "updateBounds"])
    print(result)
