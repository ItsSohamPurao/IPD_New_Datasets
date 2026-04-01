import json
import re

def extract_list(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)
    print("Processing", file_path)
    for cell in nb['cells']:
        for out in cell.get('outputs', []):
            if 'text' in out:
                text = "".join(out['text'])
                if ']' in text and '[' in text:
                    # Look for python list
                    match = re.search(r"\[\s*'[A-Za-z0-9_]+'.*?\]", text, re.DOTALL)
                    if match:
                        lst_str = match.group(0)
                        if len(lst_str.split(",")) > 10:
                            print(f"Found in {file_path}:\n{lst_str}\n")
                            return eval(lst_str)
    return None

midtr = extract_list('Comparison Results/FIFA/MIDTR_FIFA.ipynb')
msfs = extract_list('Comparison Results/FIFA/MSFS_FIFA.ipynb')

import os
with open("fifa_extracted_features.json", "w") as f:
    json.dump({"MIDTR": midtr, "MSFS": msfs}, f)
