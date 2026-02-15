import fitz
import re
import os
import shutil
import mlflow
from typing import List, Dict, Any
from pathlib import Path

from src.common import logger, parse_config

# Constants (Regex Patterns)
FIGURE_PATTERN = r"Fig(?:ure)?\.?\s*(\d+(?:\.\d+)?)"
HEADING_PATTERN = r"^(\d+(\.\d+)*)\s+[A-Z]"
COLUMN_GAP_THRESHOLD = 0.6 # Split point on page (approx)

def get_diagram_bbox(page, caption_block, split_x):
    """Finds diagrams strictly within the same column as the caption."""
    caption_rect = fitz.Rect(caption_block[:4])
    is_left_col = caption_rect.x0 < split_x
    
    col_min_x = 0 if is_left_col else split_x
    col_max_x = split_x if is_left_col else page.rect.width
    
    search_area = fitz.Rect(col_min_x, caption_rect.y0 - 300, col_max_x, caption_rect.y0)
    
    drawings = [
        d["rect"] for d in page.get_drawings() 
        if d["rect"].intersects(search_area) and d["rect"].x0 >= col_min_x and d["rect"].x1 <= col_max_x
    ]
    
    if not drawings:
        return None
        
    diagram_box = drawings[0]
    for d_rect in drawings[1:]:
        diagram_box |= d_rect
        
    return diagram_box + (-5, -5, 5, 5)

def extract_and_classify(config: Dict[str, Any]):
    """
    Step 1: Extract text and images from PDF.
    """
    logger.info("Starting Extraction Phase...")
    
    # Path setup
    # Use data/raw/Physics-11.pdf
    pdf_sourcename = config["ingestion"]["source_data"]
    pdf_path = os.path.join(config["ingestion"]["raw_data_dir"], pdf_sourcename)
    image_output_dir = config["ingestion"]["images_dir"]
    
    if not os.path.exists(pdf_path):
        # Fallback to copy from original if not in raw?
        # For now, assume it's there. But I should copy it from the parent dir if missing.
        # This is a bit tricky since I am in a nested folder.
        # I will handle copying in main.py
        logger.error(f"PDF Source not found: {pdf_path}")
        raise FileNotFoundError(f"PDF Source not found: {pdf_path}")

    doc = fitz.open(pdf_path)
    all_items = []
    
    os.makedirs(image_output_dir, exist_ok=True)
    
    for page_num, page in enumerate(doc):
        split_x = page.rect.width * COLUMN_GAP_THRESHOLD
        blocks = page.get_text("blocks")
        diagrams_on_page = []

        # 1. Image Extraction
        for b in blocks:
            text = b[4].strip().replace("\n", " ")
            match = re.search(FIGURE_PATTERN, text, re.I)
            
            if match:
                area = get_diagram_bbox(page, b, split_x)
                if area:
                    fig_id = match.group(1).replace('.', '_')
                    img_filename = f"fig_{fig_id}.png"
                    img_path = os.path.join(image_output_dir, img_filename)
                    
                    pix = page.get_pixmap(clip=area, matrix=fitz.Matrix(3, 3))
                    pix.save(img_path)
                    
                    diagrams_on_page.append({
                        "bbox": area,
                        "path": img_filename, # Store relative filename
                        "caption": text,
                        "is_left": area.x0 < split_x
                    })
        
        # 2. Text Sorting & Merging
        page_dict = page.get_text("dict")
        raw_blocks = page_dict["blocks"]
        
        left_col, right_col = [], []
        processed_captions = [d["caption"] for d in diagrams_on_page]
        
        for b in raw_blocks:
            if "lines" in b:
                text = " ".join([s["text"] for l in b["lines"] for s in l["spans"]]).strip()
                if text in processed_captions or not text or "Reprint" in text:
                    continue
                
                if b["bbox"][0] < split_x: left_col.append(b)
                else: right_col.append(b)
        
        # Insert Image Markers
        for d in diagrams_on_page:
            # We store the marker
            # The user code had [IMAGE: ./extract_images\fig_6_2.png]
            # We want [IMAGE: data/processed/images/fig_6_2.png] or just filename for easier portability?
            # Let's use the full relative path from execution root.
            rel_path = os.path.join(config["ingestion"]["images_dir"], d["path"]).replace("\\", "/")
            marker = {"type": "DIAGRAM", "bbox": d["bbox"], "value": f"[IMAGE: {rel_path}]", "caption": d["caption"]}
            if d["is_left"]: left_col.append(marker)
            else: right_col.append(marker)
            
        # Sort Columns
        left_col.sort(key=lambda x: x["bbox"][1] if "bbox" in x else x[1])
        right_col.sort(key=lambda x: x[1] if isinstance(x, list) else x["bbox"][1])
        
        # Merge
        for item in (left_col + right_col):
            if isinstance(item, dict) and "lines" in item:
                text = " ".join([s["text"] for l in item["lines"] for s in l["spans"]]).strip()
                itype = "HEADING" if re.match(HEADING_PATTERN, text) else "CONTENT"
                all_items.append({"type": itype, "value": text})
            elif isinstance(item, dict) and item.get("type") == "DIAGRAM":
                all_items.append({"type": "CONTENT", "value": item["value"]})
                all_items.append({"type": "CONTENT", "value": item["caption"]})

    logger.info(f"Classified {len(all_items)} items from {len(doc)} pages.")
    
    # MLflow Artefacts
    if os.path.exists(pdf_path):
        mlflow.log_artifact(pdf_path, artifact_path="source_data")
        
    if os.path.exists(image_output_dir):
        mlflow.log_artifacts(image_output_dir, artifact_path="extracted_images")
    
    return all_items

if __name__ == "__main__":
    pass
