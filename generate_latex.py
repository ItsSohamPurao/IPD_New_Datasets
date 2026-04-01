import json
import glob
import os

OUTPUT_FILE = r"D:\ACTUAL_STUDY_MATERIAL\IPD_NEW_DATA\feature_comparison_results.tex"
RESULTS_DIR = r"D:\ACTUAL_STUDY_MATERIAL\IPD_NEW_DATA\Comparison Results"

datasets = ["Malware", "Android Malware", "Dropout", "Diabetes", "FIFA"]

def escape_latex(text):
    """Escape all LaTeX special characters in a string."""
    text = text.strip()
    # Order matters: backslash first
    text = text.replace('\\', r'\textbackslash{}')
    text = text.replace('&', r'\&')
    text = text.replace('%', r'\%')
    text = text.replace('$', r'\$')
    text = text.replace('#', r'\#')
    text = text.replace('_', r'\_')
    text = text.replace('{', r'\{')
    text = text.replace('}', r'\}')
    text = text.replace('~', r'\textasciitilde{}')
    text = text.replace('^', r'\textasciicircum{}')
    text = text.replace('\t', ' ')
    # Handle -> arrow notation (common in Android API features)
    text = text.replace('->', r'$\rightarrow$')
    return text

def format_feature(name):
    """Format a single feature name for LaTeX (escaped + monospace)."""
    return r'\texttt{' + escape_latex(name) + '}'

def format_feature_list(features):
    """Format a list of features as a comma-separated LaTeX string."""
    if not features:
        return r'\textit{(none)}'
    return ', '.join(format_feature(f) for f in sorted(features))

# Parse the standard JSON datasets
data_map = {}
for ds in datasets:
    if ds == "FIFA":
        continue
    ds_dir = os.path.join(RESULTS_DIR, ds)
    files = glob.glob(os.path.join(ds_dir, "*.json"))
    data_map[ds] = {}
    for f in files:
        with open(f, 'r', encoding='utf-8') as file:
            try:
                res = json.load(file)
            except json.JSONDecodeError:
                continue
            algo = res.get('algorithm_name', '').upper()
            if 'CHFS' in f.upper():
                algo = 'CHFS'
            elif 'MIDTR' in f.upper():
                algo = 'MIDTR'
            elif 'MSFS' in f.upper():
                algo = 'MSFS'
            
            if 'features' in res:
                feats = res['features']
                data_map[ds][algo] = {
                    'original': res.get('dataset_info', {}).get('num_features', len(feats.get('original', []))),
                    'original_list': feats.get('original', list(set(feats['selected'] + feats['discarded']))),
                    'selected': feats['selected'],
                    'discarded': feats['discarded']
                }
            elif 'original_features' in res:
                feats = res['original_features']
                orig_list = feats.get('original', list(set(feats['selected'] + feats['discarded'])))
                data_map[ds][algo] = {
                    'original': feats.get('total_count', len(orig_list)),
                    'original_list': orig_list,
                    'selected': feats['selected'],
                    'discarded': feats['discarded']
                }
            else:
                continue

# Read FIFA custom data
data_map['FIFA'] = {}
fifa_original = ['ID', 'Name', 'FullName', 'Age', 'Height', 'Weight', 'PhotoUrl', 'Nationality', 'Potential', 'Club', 'ClubLogoUrl', 'FlagUrl', 'ValueEUR', 'WageEUR', 'PlayerUrl', 'ClubPosition', 'ClubNumber', 'ClubJoined', 'ContractUntil', 'Positions', 'ShootingTotal', 'PassingTotal', 'DribblingTotal', 'DefendingTotal', 'PhysicalityTotal', 'PaceTotal', 'Crossing', 'Finishing', 'HeadingAccuracy', 'ShortPassing', 'Volleys', 'Dribbling', 'Curve', 'FKAccuracy', 'LongPassing', 'BallControl', 'Acceleration', 'SprintSpeed', 'Agility', 'Reactions', 'Balance', 'ShotPower', 'Jumping', 'Stamina', 'Strength', 'LongShots', 'Aggression', 'Interceptions', 'Positioning', 'Vision', 'Penalties', 'Composure', 'Marking', 'StandingTackle', 'SlidingTackle', 'GKDiving', 'GKHandling', 'GKKicking', 'GKPositioning', 'GKReflexes', 'STRating', 'LWRating', 'LFRating', 'CFRating', 'RFRating', 'RWRating', 'CAMRating', 'LMRating', 'CMRating', 'RMRating', 'LWBRating', 'CDMRating', 'RWBRating', 'LBRating', 'CBRating', 'RBRating', 'GKRating', 'BaseStats', 'TotalStats', 'SkillMoves', 'WeakFoot', 'IntReputation', 'WorkRate', 'BodyType', 'RealFace']
fifa_original = [f for f in fifa_original if f not in ['NationalPosition', 'NationalNumber', 'Overall']]

# CHFS FIFA extracted manually
data_map['FIFA']['CHFS'] = {
    'original': len(fifa_original),
    'original_list': fifa_original,
    'selected': ['ID', 'Age', 'Weight', 'PhotoUrl', 'Nationality', 'Potential', 'TotalStats', 'BaseStats', 'Club', 'ValueEUR', 'ClubPosition', 'ClubNumber', 'SkillMoves', 'PaceTotal', 'ShootingTotal', 'PassingTotal', 'DribblingTotal', 'DefendingTotal', 'PhysicalityTotal', 'Finishing', 'ShortPassing', 'Volleys', 'Dribbling', 'Curve', 'LongPassing', 'Acceleration', 'SprintSpeed', 'Agility', 'ShotPower', 'Stamina', 'Strength', 'LongShots', 'Aggression', 'Interceptions', 'Positioning', 'Vision', 'Penalties', 'Composure', 'Marking', 'GKHandling', 'STRating', 'LWBRating']
}
data_map['FIFA']['CHFS']['discarded'] = [f for f in fifa_original if f not in data_map['FIFA']['CHFS']['selected']]

# MIDTR FIFA extracted computationally
with open(r"D:\ACTUAL_STUDY_MATERIAL\IPD_NEW_DATA\fifa_extracted_features.json", 'r') as f:
    fifa_ext = json.load(f)
data_map['FIFA']['MIDTR'] = {
    'original': len(fifa_original),
    'original_list': fifa_original,
    'selected': fifa_ext['MIDTR'],
}
data_map['FIFA']['MIDTR']['discarded'] = [f for f in fifa_original if f not in data_map['FIFA']['MIDTR']['selected']]

# Prepare for generation (Wait for MSFS script output)
def build_latex():
    # Load MSFS FIFA features dynamically
    try:
        with open('fifa_msfs_features.json', 'r') as f:
            msfs_fifa = json.load(f)
            data_map['FIFA']['MSFS'] = {
                'original': len(fifa_original),
                'original_list': fifa_original,
                'selected': msfs_fifa,
                'discarded': [f for f in fifa_original if f not in msfs_fifa]
            }
    except FileNotFoundError:
        print("Waiting for MSFS Features...")
        return
    
    latex_content = []
    latex_content.append(r"""\documentclass[11pt]{article}
\usepackage{geometry}
\geometry{a4paper, margin=1in}
\usepackage{longtable}
\usepackage{array}
\usepackage{multirow}
\usepackage{booktabs}
\usepackage{hyperref}
\usepackage{parskip}
\usepackage[table]{xcolor}

\title{\textbf{Feature Selection Comparison Report}}
\author{Data Analysis Team}
\date{\today}

\begin{document}
\maketitle

\section*{Executive Summary}
This document presents a comprehensive comparative analysis of three distinct feature selection algorithms applied across five diverse datasets: \textbf{Malware, Android Malware (TUANDROMD), Dropout, Diabetes, and FIFA}. The primary goal is to identify which predictive variables (features) are most critical for each dataset and to understand the behavior of the different feature selection methods.

\section*{Algorithm Overview}
Understanding the three hybrid algorithms used in this experiment is key to interpreting the results:
\begin{itemize}
    \item \textbf{CHFS (Complementary Hybrid Feature Selection):} A conservative method that strictly strips away redundant and low-variance features first, then uses a multi-perspective voting mechanism. It typically selects fewer, highly distinct features.
    \item \textbf{MIDTR (Mutual Information + Decision Tree):} Focuses on the non-linear relationship between features and the target variable. It often captures complex dependencies but can be slightly more inclusive.
    \item \textbf{MSFS (Hybrid using RFE \& ExtraTrees):} Combines Mutual Information with Recursive Feature Elimination (RFE) and ExtraTrees algorithms. It evaluates how features interact as a group, often retaining larger feature subsets compared to the others.
\end{itemize}

\tableofcontents
\newpage
""")

    for ds, algorithms in data_map.items():
        latex_content.append(r"\newpage")
        latex_content.append(f"\\section{{Dataset Analysis: {ds}}}")
        
        main_algo = list(algorithms.keys())[0]
        orig_list = algorithms[main_algo]['original_list']
        total_feats = algorithms[main_algo]['original']
        
        # Dataset Context
        latex_content.append(r"\subsection{Overview}")
        latex_content.append(f"The \\textbf{{{ds}}} dataset originally comprises \\textbf{{{total_feats} features}}. The goal of feature selection here is to reduce dimensionality without sacrificing model performance, removing noise and redundant data.\\\\")
        
        # Summary Table
        latex_content.append(r"\subsection{Selection Summary}")
        latex_content.append(r"\begin{table}[h!]")
        latex_content.append(r"\centering")
        latex_content.append(r"\begin{tabular}{l c c}")
        latex_content.append(r"\toprule")
        latex_content.append(r"\textbf{Algorithm} & \textbf{Features Selected} & \textbf{Features Discarded} \\")
        latex_content.append(r"\midrule")
        for algo in ['CHFS', 'MIDTR', 'MSFS']:
            if algo in algorithms:
                sel_count = len(algorithms[algo]['selected'])
                disc_count = len(algorithms[algo]['discarded'])
                latex_content.append(f"{algo} & {sel_count} & {disc_count} \\\\")
        latex_content.append(r"\bottomrule")
        latex_content.append(r"\end{tabular}")
        latex_content.append(f"\\caption{{Summary of Feature Selection Counts for {ds}}}")
        latex_content.append(r"\end{table}")

        # Permutations List First (most interesting part)
        latex_content.append(r"\subsection{Feature Overlap (Consensus)}")
        latex_content.append(r"The overlap between algorithms indicates the \textit{core} predictive features of the dataset. Features selected by all three algorithms are considered highly robust.")
        
        if 'CHFS' in algorithms and 'MIDTR' in algorithms and 'MSFS' in algorithms:
            chfs_s = set(algorithms['CHFS']['selected'])
            midtr_s = set(algorithms['MIDTR']['selected'])
            msfs_s = set(algorithms['MSFS']['selected'])
            
            all_three = chfs_s & midtr_s & msfs_s
            chfs_midtr = (chfs_s & midtr_s) - all_three
            chfs_msfs = (chfs_s & msfs_s) - all_three
            midtr_msfs = (midtr_s & msfs_s) - all_three
            
            latex_content.append(r"\begin{itemize}")
            latex_content.append(f"\\item \\textbf{{Core Consensus -- Selected by ALL three ({len(all_three)}):}} \\\\ " + format_feature_list(all_three))
            latex_content.append(f"\\item \\textbf{{Selected by CHFS \\& MIDTR ONLY ({len(chfs_midtr)}):}} \\\\ " + format_feature_list(chfs_midtr))
            latex_content.append(f"\\item \\textbf{{Selected by CHFS \\& MSFS ONLY ({len(chfs_msfs)}):}} \\\\ " + format_feature_list(chfs_msfs))
            latex_content.append(f"\\item \\textbf{{Selected by MIDTR \\& MSFS ONLY ({len(midtr_msfs)}):}} \\\\ " + format_feature_list(midtr_msfs))
            latex_content.append(r"\end{itemize}")

        # Detailed breakdown
        latex_content.append(r"\subsection{Detailed Algorithm Breakdown}")
        for algo in ['CHFS', 'MIDTR', 'MSFS']:
            if algo not in algorithms: continue
            sel = algorithms[algo]['selected']
            disc = algorithms[algo]['discarded']
            latex_content.append(f"\\subsubsection*{{Algorithm: {algo}}}")
            latex_content.append(f"\\textbf{{Selected ({len(sel)} parameters):}} \\\\ " + format_feature_list(sel) + "\\vspace{0.3cm}\\\\")
            latex_content.append(f"\\textbf{{Discarded ({len(disc)} parameters):}} \\\\ " + format_feature_list(disc) + "\\vspace{0.5cm}")
            
    # Inferences Section
    latex_content.append(r"""
\newpage
\section{Inferences and Conclusion}

\subsection*{1. Feature Robustness across Methodologies}
By comparing three fundamentally different algorithms, we isolate the variables that hold true predictive power regardless of mathematical bias. Features that fall into the \textbf{"Core Consensus"} (selected by all three) form the absolute baseline needed for an accurate predictive model. 

\subsection*{2. Algorithm Behavioral Patterns}
\begin{itemize}
    \item \textbf{CHFS} frequently yields the smallest feature sets. By aggressively stripping linearly correlated variables prioritizing redundancy reduction, it is highly optimized for performance and speed.
    \item \textbf{MIDTR} sits in the middle ground, prioritizing isolated information gain without heavily penalizing structured redundancies. 
    \item \textbf{MSFS} tends to behave the most permissively (seen vividly in datasets with hundreds of features like TUANDROMD). Because ExtraTrees and RFECV value the collective interaction of features, MSFS often keeps combinations of features that individually seem weak.
\end{itemize}

\subsection*{3. Practical Takeaways}
For high-resource production environments where maximum model fidelity is required, the \textbf{union} or \textbf{MSFS} selections are preferable to maintain deep structural interactions in the data. Conversely, for mobile phones or low-latency systems (e.g., Android Malware detection on-device), deploying models using only the \textbf{Core Consensus} or \textbf{CHFS} subset will provide near-equivalent performance while drastically minimizing computational overhead and memory limits.

\end{document}
""")
    
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        f.write("\n".join(latex_content))
    print(f"LaTeX Document Generated: {OUTPUT_FILE}")

if __name__ == "__main__":
    build_latex()
