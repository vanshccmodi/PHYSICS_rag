import json
import os
import mlflow
from typing import List, Dict, Any, Union
from src.common import logger

def build_hierarchy(classified_items: List[Dict[str, str]]) -> Dict[str, Any]:
    """
    Step 2: Convert classified items into a structured JSON hierarchy.
    """
    logger.info("Building content hierarchy...")
    
    root = {
        "chapter_title": "SYSTEMS OF PARTICLES AND ROTATIONAL MOTION", # Could be dynamic?
        "sections": [], 
        "exercises": [],
        "preamble": []
    }
    
    curr_sec = {"id": None, "title": None, "content": [], "subsections": []}
    curr_subsec = None
    in_exercises = False
    
    # We need to buffer content if we haven't hit a section yet (preamble).
    
    for item in classified_items:
        itype, ivalue = item["type"], item["value"]
        
        # 1. Exercise Handling
        if itype == "EXERCISE" or in_exercises:
            if "EXERCISES" in ivalue.upper(): in_exercises = True
            root["exercises"].append(ivalue)
            continue
            
        # 2. Structure Handling
        if itype == "HEADING":
            id_tag = ivalue.split()[0] # e.g. "6.1"
            level = id_tag.count('.') # 1 for 6.1, 2 for 6.1.1
            
            # Start New Section
            if level == 1:
                if curr_sec.get("id"):
                    root["sections"].append(curr_sec)
                
                curr_sec = {"id": id_tag, "title": ivalue, "content": [], "subsections": []}
                curr_subsec = None
                
            # Start New Subsection
            elif level == 2 and curr_sec.get("id"):
                curr_subsec = {"id": id_tag, "title": ivalue, "content": []}
                curr_sec["subsections"].append(curr_subsec)
                
            continue # Don't add heading as content
            
        # 3. Content Handling
        if curr_subsec:
            curr_subsec["content"].append(ivalue)
        elif curr_sec.get("id"):
            curr_sec["content"].append(ivalue)
        else:
            root["preamble"].append(ivalue)

    # Append last section
    if curr_sec.get("id"):
        root["sections"].append(curr_sec)
        
    logger.info(f"Built {len(root['sections'])} sections.")
    return root

def convert_to_json(data: List[Dict[str, Any]], output_path: str):
    hierarchy = build_hierarchy(data)
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(hierarchy, f, indent=4, ensure_ascii=False)
        
    logger.info(f"Structure saved to {output_path}")
    mlflow.log_artifact(output_path, artifact_path="processed_data")
    return hierarchy
