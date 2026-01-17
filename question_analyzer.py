"""
Question Analyzer Module for KnowledgeWeaver

This module analyzes questions to determine their type and complexity,
and suggests appropriate answer styles and formats.
"""

import re
from typing import Dict, Tuple

# Question type patterns
QUESTION_PATTERNS = {
    "what": r"\bwhat\b",
    "who": r"\bwho\b",
    "when": r"\bwhen\b",
    "where": r"\bwhere\b",
    "why": r"\bwhy\b",
    "how": r"\bhow\b",
    "which": r"\bwhich\b",
    "can": r"\bcan\b",
    "is": r"\bis\b|\bare\b",
    "do": r"\bdo\b|\bdoes\b",
    "compare": r"\bcompare\b|\bcomparison\b|\bdifference\b|\bdifferent\b|\bversus\b|\bvs\b",
    "list": r"\blist\b|\bname\b|\bidentify\b",
    "explain": r"\bexplain\b|\bdescribe\b|\belaborate\b",
    "analyze": r"\banalyze\b|\banalysis\b|\bexamine\b",
    "step": r"\bstep\b|\bprocedure\b|\bprocess\b|\bhow to\b",
    "complex": r"\brelationship\b|\binteraction\b|\bimpact\b|\beffect\b|\binfluence\b"
}

# Complexity indicators
COMPLEXITY_INDICATORS = {
    "multiple_questions": r"\?.*\?",  # Multiple question marks
    "conjunction": r"\band\b|\bor\b|\bas well as\b|\balong with\b",
    "complex_terms": r"\brelationship\b|\binteraction\b|\bcorrelation\b|\bcausation\b",
    "hypothetical": r"\bif\b|\bwould\b|\bcould\b|\bmight\b|\bpossible\b|\bscenario\b",
    "comparison": r"\bcompare\b|\bcontrast\b|\bdifference\b|\bsimilar\b|\bdissimilar\b|\bversus\b|\bvs\b",
    "analysis": r"\banalyze\b|\banalysis\b|\bevaluate\b|\bassess\b|\bcritique\b|\bexamine\b",
    "detailed": r"\bdetailed\b|\bcomprehensive\b|\bthorough\b|\bin-depth\b|\belaborate\b"
}

def analyze_question(question: str) -> Dict:
    """
    Analyze a question to determine its type, complexity, and suggested answer format.
    
    Args:
        question: The question to analyze
        
    Returns:
        A dictionary with analysis results
    """
    question = question.lower()
    
    # Identify question types
    question_types = []
    for q_type, pattern in QUESTION_PATTERNS.items():
        if re.search(pattern, question):
            question_types.append(q_type)
    
    # Identify complexity indicators
    complexity_factors = []
    for factor, pattern in COMPLEXITY_INDICATORS.items():
        if re.search(pattern, question):
            complexity_factors.append(factor)
    
    # Count words as a basic complexity measure
    word_count = len(question.split())
    
    # Determine complexity level
    complexity_level = "simple"
    if len(complexity_factors) >= 2 or word_count > 20:
        complexity_level = "moderate"
    if len(complexity_factors) >= 4 or word_count > 30:
        complexity_level = "complex"
    
    # Suggest answer style and format based on analysis
    suggested_style, suggested_format = suggest_answer_format(question_types, complexity_factors, complexity_level)
    
    return {
        "question_types": question_types,
        "complexity_factors": complexity_factors,
        "complexity_level": complexity_level,
        "word_count": word_count,
        "suggested_style": suggested_style,
        "suggested_format": suggested_format
    }

def suggest_answer_format(question_types: list, complexity_factors: list, complexity_level: str) -> Tuple[str, str]:
    """
    Suggest appropriate answer style and format based on question analysis.
    
    Args:
        question_types: List of identified question types
        complexity_factors: List of identified complexity factors
        complexity_level: Overall complexity level
        
    Returns:
        Tuple of (suggested_style, suggested_format)
    """
    # Default values
    suggested_style = "Concise"
    suggested_format = "Bullet Points"
    
    # Adjust based on question types
    if any(q_type in ["explain", "analyze", "why", "how"] for q_type in question_types):
        suggested_style = "Detailed"
        suggested_format = "Paragraphs"
    
    if any(q_type in ["list", "what", "who", "when", "where"] for q_type in question_types):
        suggested_format = "Bullet Points"
    
    if any(q_type in ["step", "process", "procedure"] for q_type in question_types):
        suggested_format = "Step-by-Step"
    
    if any(q_type in ["compare", "comparison", "versus", "vs"] for q_type in question_types):
        suggested_format = "Paragraphs"
    
    # Adjust based on complexity
    if complexity_level == "moderate":
        suggested_style = "Detailed"
    
    if complexity_level == "complex":
        suggested_style = "Comprehensive"
        if "step" not in question_types:
            suggested_format = "Paragraphs"
    
    # Adjust based on specific complexity factors
    if "multiple_questions" in complexity_factors:
        suggested_style = "Comprehensive"
    
    if "hypothetical" in complexity_factors:
        suggested_format = "Paragraphs"
    
    if "detailed" in complexity_factors:
        suggested_style = "Comprehensive"
    
    return suggested_style, suggested_format

def get_question_type_description(question_types: list) -> str:
    """
    Generate a human-readable description of the question type.
    
    Args:
        question_types: List of identified question types
        
    Returns:
        A string describing the question type
    """
    if not question_types:
        return "General question"
    
    primary_types = {
        "what": "Factual question",
        "who": "Person identification question",
        "when": "Time-related question",
        "where": "Location question",
        "why": "Reason/explanation question",
        "how": "Process/method question",
        "compare": "Comparison question",
        "list": "Listing question",
        "explain": "Explanation question",
        "analyze": "Analysis question",
        "step": "Procedural question",
        "complex": "Complex relationship question"
    }
    
    # Prioritize certain question types
    for priority_type in ["complex", "analyze", "explain", "compare", "step", "why", "how", "what"]:
        if priority_type in question_types:
            return primary_types.get(priority_type, "General question")
    
    # Default to the first type found
    return primary_types.get(question_types[0], "General question")
