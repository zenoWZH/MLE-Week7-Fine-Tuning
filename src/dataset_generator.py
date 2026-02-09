"""
Dataset Generator Module

Generates synthetic training data for fine-tuning.
"""

from typing import List, Dict
import json
from pathlib import Path


class DatasetGenerator:
    """Generates synthetic datasets for fine-tuning."""
    
    def __init__(self, llm_client=None):
        """
        Initialize dataset generator.
        
        Args:
            llm_client: LLM client for generating synthetic data
        """
        self.llm_client = llm_client
        self.dataset = []
    
    def generate_qa_pairs(
        self,
        topics: List[str],
        num_per_topic: int = 10
    ) -> List[Dict]:
        """
        Generate Q&A pairs for topics.
        
        Args:
            topics: List of topics
            num_per_topic: Questions per topic
            
        Returns:
            List of Q&A pairs
        """
        qa_pairs = []
        
        for topic in topics:
            for i in range(num_per_topic):
                if self.llm_client:
                    # Use LLM to generate
                    prompt = f"Generate a question and detailed answer about {topic}. Return as JSON with 'question' and 'answer' fields."
                    response = self.llm_client.generate(prompt)
                    
                    try:
                        qa = json.loads(response)
                        qa_pairs.append(qa)
                    except:
                        pass
                else:
                    # Template fallback
                    qa_pairs.append({
                        'question': f"Question {i+1} about {topic}",
                        'answer': f"Answer about {topic}"
                    })
        
        self.dataset.extend(qa_pairs)
        return qa_pairs
    
    def format_for_training(
        self,
        qa_pairs: List[Dict],
        format_type: str = "instruction"
    ) -> List[Dict]:
        """
        Format Q&A pairs for training.
        
        Args:
            qa_pairs: List of Q&A pairs
            format_type: Format type ('instruction', 'chat', 'completion')
            
        Returns:
            Formatted training examples
        """
        formatted = []
        
        for qa in qa_pairs:
            if format_type == "instruction":
                formatted.append({
                    'instruction': qa['question'],
                    'output': qa['answer']
                })
            elif format_type == "chat":
                formatted.append({
                    'messages': [
                        {'role': 'user', 'content': qa['question']},
                        {'role': 'assistant', 'content': qa['answer']}
                    ]
                })
            elif format_type == "completion":
                formatted.append({
                    'prompt': qa['question'],
                    'completion': qa['answer']
                })
        
        return formatted
    
    def save_dataset(
        self,
        output_path: Path,
        format_type: str = "jsonl"
    ) -> None:
        """
        Save dataset to file.
        
        Args:
            output_path: Output file path
            format_type: File format ('jsonl', 'json')
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if format_type == "jsonl":
            with open(output_path, 'w') as f:
                for item in self.dataset:
                    f.write(json.dumps(item) + '\n')
        else:
            with open(output_path, 'w') as f:
                json.dump(self.dataset, f, indent=2)
    
    def load_dataset(self, input_path: Path) -> List[Dict]:
        """
        Load dataset from file.
        
        Args:
            input_path: Input file path
            
        Returns:
            Loaded dataset
        """
        input_path = Path(input_path)
        
        if input_path.suffix == '.jsonl':
            dataset = []
            with open(input_path, 'r') as f:
                for line in f:
                    dataset.append(json.loads(line))
        else:
            with open(input_path, 'r') as f:
                dataset = json.load(f)
        
        self.dataset = dataset
        return dataset
    
    def validate_dataset(self) -> Dict:
        """
        Validate dataset quality.
        
        Returns:
            Validation statistics
        """
        stats = {
            'total_examples': len(self.dataset),
            'avg_question_length': 0,
            'avg_answer_length': 0,
            'empty_examples': 0
        }
        
        if not self.dataset:
            return stats
        
        question_lengths = []
        answer_lengths = []
        
        for item in self.dataset:
            q = item.get('question', item.get('instruction', ''))
            a = item.get('answer', item.get('output', ''))
            
            if not q or not a:
                stats['empty_examples'] += 1
            
            question_lengths.append(len(q.split()))
            answer_lengths.append(len(a.split()))
        
        if question_lengths:
            stats['avg_question_length'] = sum(question_lengths) / len(question_lengths)
        if answer_lengths:
            stats['avg_answer_length'] = sum(answer_lengths) / len(answer_lengths)
        
        return stats
