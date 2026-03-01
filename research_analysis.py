"""
research_analysis.py - Extracts research gaps from text.
"""
import re
from typing import List

def extract_research_gaps(text: str) -> List[str]:
    """
    Use simple sentence matching to find research gaps.
    Matches sentences containing: however, limitation, future work, challenge, open problem.
    Returns top 3 matches.
    """
    gaps = []
    # Simple sentence splitting
    sentences = re.split(r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?)\s', text)
    
    keywords = ["however", "limitation", "future work", "challenge", "open problem"]
    
    for sentence in sentences:
        sentence_lower = sentence.lower()
        if any(kw in sentence_lower for kw in keywords):
            gaps.append(sentence.strip())
            if len(gaps) >= 3:
                break
                
    return gaps
