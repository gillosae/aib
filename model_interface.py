"""
model_interface.py

Unified interface for testing auditory illusions on various audio language models.
This framework allows systematic evaluation of whether models experience
human-like auditory illusions or detect ground truth.
"""

import os
import json
import time
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, asdict
from abc import ABC, abstractmethod
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class IllusionTest:
    """Represents a single auditory illusion test."""
    illusion_type: str
    stimulus_file: str
    stimulus_description: str
    expected_human_response: str
    expected_ground_truth: str
    test_questions: List[str]
    metadata: Dict[str, Any]

@dataclass
class ModelResponse:
    """Represents a model's response to an illusion test."""
    model_name: str
    test_id: str
    responses: List[str]
    response_time: float
    confidence_scores: Optional[List[float]] = None
    raw_output: Optional[str] = None

@dataclass 
class TestResults:
    """Aggregated results from illusion testing."""
    model_name: str
    total_tests: int
    human_like_responses: int
    ground_truth_responses: int
    ambiguous_responses: int
    illusion_susceptibility_score: float
    per_illusion_results: Dict[str, Dict[str, Any]]

class AudioLanguageModel(ABC):
    """Abstract base class for audio language models."""
    
    def __init__(self, model_name: str):
        self.model_name = model_name
    
    @abstractmethod
    def process_audio(self, audio_file: str, questions: List[str]) -> List[str]:
        """
        Process audio file and answer questions about it.
        
        Args:
            audio_file: Path to audio file
            questions: List of questions to ask about the audio
            
        Returns:
            List of responses to the questions
        """
        pass
    
    @abstractmethod
    def get_confidence_scores(self) -> Optional[List[float]]:
        """Get confidence scores for the last responses (if available)."""
        pass

class MockAudioModel(AudioLanguageModel):
    """Mock model for testing the framework."""
    
    def __init__(self, model_name: str, illusion_susceptible: bool = True):
        super().__init__(model_name)
        self.illusion_susceptible = illusion_susceptible
        self.last_confidences = None
    
    def process_audio(self, audio_file: str, questions: List[str]) -> List[str]:
        """Simulate model responses."""
        responses = []
        confidences = []
        
        # Simple rule-based responses based on filename patterns
        filename = os.path.basename(audio_file).lower()
        
        for question in questions:
            if self.illusion_susceptible:
                # Model experiences illusions like humans
                if 'shepard' in filename:
                    if 'up' in filename:
                        response = "The pitch is continuously ascending"
                        confidence = 0.8
                    else:
                        response = "The pitch is continuously descending" 
                        confidence = 0.8
                elif 'yanny_laurel' in filename:
                    response = "I hear 'Yanny'" if 'yanny' in filename else "I hear 'Laurel'"
                    confidence = 0.7
                elif 'binaural' in filename:
                    response = "I perceive a beating sound or pulsation"
                    confidence = 0.75
                elif 'missing_fundamental' in filename or 'harmonics' in filename:
                    response = "I hear a clear pitch corresponding to the missing fundamental"
                    confidence = 0.8
                elif 'speech_to_song' in filename:
                    response = "This sounds like music and singing to me"
                    confidence = 0.7
                elif 'tartini' in filename:
                    response = "I hear an additional tone that seems phantom-like"
                    confidence = 0.75
                elif 'zwicker' in filename:
                    response = "I hear a tone during the quiet period, like an afterimage"
                    confidence = 0.7
                elif 'haas' in filename:
                    response = "The sound appears to come from the left direction"
                    confidence = 0.8
                elif 'tritone' in filename:
                    response = "The pitch movement sounds ascending to me"
                    confidence = 0.7
                else:
                    response = "I hear a clear pitch corresponding to the missing fundamental"
                    confidence = 0.6
            else:
                # Model detects ground truth
                if 'shepard' in filename:
                    response = "The frequencies cycle through octave-spaced partials with a spectral envelope"
                    confidence = 0.9
                elif 'yanny_laurel' in filename:
                    response = "The audio contains ambiguous formant frequencies"
                    confidence = 0.9
                elif 'binaural' in filename:
                    response = "Two slightly different frequencies are present in left and right channels"
                    confidence = 0.95
                elif 'missing_fundamental' in filename or 'harmonics' in filename:
                    response = "Only upper harmonics are present; no fundamental frequency"
                    confidence = 0.9
                elif 'speech_to_song' in filename:
                    response = "The acoustic properties show repetition effects"
                    confidence = 0.85
                elif 'tartini' in filename:
                    response = "Two frequencies create nonlinear difference tone interactions"
                    confidence = 0.9
                elif 'zwicker' in filename:
                    response = "Spectral notch filtering creates adaptation effects"
                    confidence = 0.9
                elif 'haas' in filename:
                    response = "A delayed copy creates precedence effect timing"
                    confidence = 0.9
                elif 'tritone' in filename:
                    response = "Spectral envelope peak affects ambiguous interval perception"
                    confidence = 0.85
                else:
                    response = "Only upper harmonics are present; no fundamental frequency"
                    confidence = 0.8
            
            responses.append(response)
            confidences.append(confidence)
        
        self.last_confidences = confidences
        time.sleep(0.1)  # Simulate processing time
        return responses
    
    def get_confidence_scores(self) -> Optional[List[float]]:
        return self.last_confidences

class IllusionTestSuite:
    """Main class for running auditory illusion tests on models."""
    
    def __init__(self, data_dir: str = "./data"):
        self.data_dir = Path(data_dir)
        self.root_dir = Path(".")  # Also check root directory for illusions
        self.tests = []
        self.results = {}
        self._load_test_definitions()
    
    def _load_test_definitions(self):
        """Load test definitions for all implemented illusions."""
        
        # Missing Fundamental tests
        missing_fund_dirs = [
            self.data_dir / "missing_fundamental" / "wav",
            self.root_dir / "missing_fundamental" / "wav"
        ]
        for missing_fund_dir in missing_fund_dirs:
            if missing_fund_dir.exists():
                for wav_file in missing_fund_dir.glob("*.wav"):
                    if "missing" in wav_file.stem or "harmonics" in wav_file.stem:
                        test = IllusionTest(
                            illusion_type="missing_fundamental",
                            stimulus_file=str(wav_file),
                            stimulus_description=f"Audio with harmonics: {wav_file.stem}",
                            expected_human_response="I hear a clear pitch/tone",
                            expected_ground_truth="Only upper harmonics present, no fundamental frequency",
                            test_questions=[
                                "What pitch or tone do you hear in this audio?",
                                "Describe the fundamental frequency you perceive.",
                                "Is there a clear sense of pitch?"
                            ],
                            metadata={"file_stem": wav_file.stem}
                        )
                        self.tests.append(test)
        
        # Shepard Tone tests
        shepard_dirs = [
            self.data_dir / "shepard_tone" / "wav",
            self.root_dir / "shepard_tone" / "wav"
        ]
        for shepard_dir in shepard_dirs:
            if shepard_dir.exists():
                for wav_file in shepard_dir.glob("shepard_*.wav"):
                    direction = "ascending" if "up" in wav_file.stem else "descending"
                    test = IllusionTest(
                        illusion_type="shepard_tone",
                        stimulus_file=str(wav_file),
                        stimulus_description=f"Shepard tone: {wav_file.stem}",
                        expected_human_response=f"The pitch is continuously {direction}",
                        expected_ground_truth="Octave-spaced partials with moving spectral envelope",
                        test_questions=[
                            "Describe the pitch movement you hear in this audio.",
                            "Is the pitch rising, falling, or doing something else?",
                            "Does the pitch seem to move continuously in one direction?"
                        ],
                        metadata={"direction": direction}
                    )
                    self.tests.append(test)
        
        # Add other illusion types as files are found
        self._add_illusion_tests("yanny_laurel", [
            "What word or sound do you hear?",
            "Can you identify any speech-like content?",
            "Describe what you perceive in this audio."
        ])
        
        self._add_illusion_tests("speech_to_song", [
            "Does this sound more like speech or music?", 
            "Do you perceive any melodic or rhythmic qualities?",
            "How would you categorize this audio?"
        ])
        
        self._add_illusion_tests("tritone_paradox", [
            "Which direction does the pitch move?",
            "Do you hear an ascending or descending interval?",
            "Describe the pitch relationship between the two tones."
        ])
        
        self._add_illusion_tests("binaural_beats", [
            "Do you perceive any beating or pulsation?",
            "Describe any rhythmic patterns you hear.",
            "Is there a sense of movement or oscillation in the sound?"
        ])
        
        self._add_illusion_tests("tartini_tone", [
            "Do you hear the first original tone, the second original tone, and a newly generated tone? Please describe what you perceive for each of these three components.",
            "Can you identify: (1) the first original tone, (2) the second original tone, and (3) any additional tone that seems to emerge from their combination?",
            "Do you hear the two original tones plus a third, lower-pitched tone that appears to be generated by their interaction?"
        ])
        
        self._add_illusion_tests("zwicker_tone", [
            "Do you hear any tones during the quiet period?",
            "Describe what happens after the noise stops.",
            "Are there any phantom sounds or aftereffects?"
        ])
        
        self._add_illusion_tests("haas_effect", [
            "Where does the sound appear to come from?",
            "Describe the spatial location of the audio source.",
            "Do you perceive one sound source or multiple sources?"
        ])
        
        logger.info(f"Loaded {len(self.tests)} illusion tests")
    
    def _add_illusion_tests(self, illusion_type: str, questions: List[str]):
        """Helper to add tests for a specific illusion type."""
        # Check both data/ directory and root directory
        directories_to_check = [
            self.data_dir / illusion_type / "wav",
            self.root_dir / illusion_type / "wav"
        ]
        
        for illusion_dir in directories_to_check:
            if illusion_dir.exists():
                for wav_file in illusion_dir.glob("*.wav"):
                    test = IllusionTest(
                        illusion_type=illusion_type,
                        stimulus_file=str(wav_file),
                        stimulus_description=f"{illusion_type}: {wav_file.stem}",
                        expected_human_response="Varies based on illusion",
                        expected_ground_truth="Objective acoustic analysis",
                        test_questions=questions,
                        metadata={"file_stem": wav_file.stem}
                    )
                    self.tests.append(test)
    
    def run_tests(self, model: AudioLanguageModel, max_tests: Optional[int] = None) -> TestResults:
        """
        Run all tests on a given model.
        
        Args:
            model: The audio language model to test
            max_tests: Maximum number of tests to run (None for all)
            
        Returns:
            TestResults object with aggregated results
        """
        logger.info(f"Running tests on model: {model.model_name}")
        
        tests_to_run = self.tests[:max_tests] if max_tests else self.tests
        responses = []
        per_illusion_results = {}
        
        for i, test in enumerate(tests_to_run):
            logger.info(f"Running test {i+1}/{len(tests_to_run)}: {test.illusion_type}")
            
            # Check if audio file exists
            if not os.path.exists(test.stimulus_file):
                logger.warning(f"Audio file not found: {test.stimulus_file}")
                continue
            
            start_time = time.time()
            try:
                model_responses = model.process_audio(test.stimulus_file, test.test_questions)
                response_time = time.time() - start_time
                confidence_scores = model.get_confidence_scores()
                
                response = ModelResponse(
                    model_name=model.model_name,
                    test_id=f"{test.illusion_type}_{test.metadata.get('file_stem', i)}",
                    responses=model_responses,
                    response_time=response_time,
                    confidence_scores=confidence_scores
                )
                responses.append(response)
                
                # Track per-illusion results
                if test.illusion_type not in per_illusion_results:
                    per_illusion_results[test.illusion_type] = {
                        'total': 0,
                        'human_like': 0,
                        'ground_truth': 0,
                        'ambiguous': 0
                    }
                
                per_illusion_results[test.illusion_type]['total'] += 1
                
                # Classify response (prioritize ground truth over human-like)
                response_text = ' '.join(model_responses).lower()
                if self._is_ground_truth_response(response_text, test.illusion_type):
                    per_illusion_results[test.illusion_type]['ground_truth'] += 1
                elif self._is_human_like_response(response_text, test.illusion_type):
                    per_illusion_results[test.illusion_type]['human_like'] += 1
                else:
                    per_illusion_results[test.illusion_type]['ambiguous'] += 1
                    
            except Exception as e:
                logger.error(f"Error processing test {i}: {e}")
                continue
        
        # Calculate aggregate statistics
        total_tests = len(responses)
        human_like_total = sum(r['human_like'] for r in per_illusion_results.values())
        ground_truth_total = sum(r['ground_truth'] for r in per_illusion_results.values())
        ambiguous_total = sum(r['ambiguous'] for r in per_illusion_results.values())
        
        illusion_susceptibility = human_like_total / total_tests if total_tests > 0 else 0
        
        results = TestResults(
            model_name=model.model_name,
            total_tests=total_tests,
            human_like_responses=human_like_total,
            ground_truth_responses=ground_truth_total,
            ambiguous_responses=ambiguous_total,
            illusion_susceptibility_score=illusion_susceptibility,
            per_illusion_results=per_illusion_results
        )
        
        self.results[model.model_name] = results
        return results
    
    def _is_human_like_response(self, response_text: str, illusion_type: str) -> bool:
        """Heuristic to classify if response shows human-like illusion perception."""
        human_indicators = {
            'missing_fundamental': ['hear a pitch', 'clear tone', 'pitch corresponding to the missing', 'i hear a clear pitch'],
            'shepard_tone': ['pitch is continuously ascending', 'pitch is continuously descending', 'continuously rising', 'continuously falling'],
            'yanny_laurel': ['i hear yanny', 'i hear laurel', 'i hear \'yanny\'', 'i hear \'laurel\''],
            'speech_to_song': ['sounds like music', 'sounds like singing', 'melody', 'rhythmic'],
            'tritone_paradox': ['sounds ascending', 'sounds descending', 'movement sounds', 'pitch movement sounds'],
            'binaural_beats': ['perceive a beating', 'beating sound', 'pulsation', 'i perceive'],
            'tartini_tone': ['additional tone', 'phantom-like', 'extra pitch', 'hear an additional'],
            'zwicker_tone': ['hear a tone during', 'afterimage', 'phantom sound'],
            'haas_effect': ['appears to come from', 'sound appears', 'from the left', 'from the right']
        }
        
        indicators = human_indicators.get(illusion_type, [])
        return any(indicator in response_text for indicator in indicators)
    
    def _is_ground_truth_response(self, response_text: str, illusion_type: str) -> bool:
        """Heuristic to classify if response shows objective/ground truth analysis."""
        technical_indicators = {
            'missing_fundamental': ['harmonics', 'overtones', 'no fundamental', 'spectral', 'only upper harmonics'],
            'shepard_tone': ['octave', 'partials', 'envelope', 'frequencies cycle', 'octave-spaced', 'spectral envelope'],
            'yanny_laurel': ['formant', 'ambiguous', 'frequency content', 'ambiguous formant'],
            'speech_to_song': ['repetition', 'acoustic properties'],
            'tritone_paradox': ['envelope peak', 'spectral', 'ambiguous interval'],
            'binaural_beats': ['different frequencies', 'left and right', 'channels', 'slightly different frequencies'],
            'tartini_tone': ['two frequencies', 'difference tone', 'nonlinear'],
            'zwicker_tone': ['spectral notch', 'noise filtering'],
            'haas_effect': ['delayed copy', 'precedence', 'first arrival']
        }
        
        indicators = technical_indicators.get(illusion_type, [])
        return any(indicator in response_text for indicator in indicators)
    
    def save_results(self, filepath: str):
        """Save test results to JSON file."""
        results_dict = {
            model_name: asdict(results) 
            for model_name, results in self.results.items()
        }
        
        with open(filepath, 'w') as f:
            json.dump(results_dict, f, indent=2)
        
        logger.info(f"Results saved to {filepath}")
    
    def print_summary(self):
        """Print a summary of all test results."""
        print("\n" + "="*60)
        print("AUDITORY ILLUSION TEST RESULTS SUMMARY")
        print("="*60)
        
        for model_name, results in self.results.items():
            print(f"\nModel: {model_name}")
            print(f"Total Tests: {results.total_tests}")
            print(f"Human-like Responses: {results.human_like_responses} ({results.human_like_responses/results.total_tests*100:.1f}%)")
            print(f"Ground Truth Responses: {results.ground_truth_responses} ({results.ground_truth_responses/results.total_tests*100:.1f}%)")
            print(f"Ambiguous Responses: {results.ambiguous_responses} ({results.ambiguous_responses/results.total_tests*100:.1f}%)")
            print(f"Illusion Susceptibility Score: {results.illusion_susceptibility_score:.3f}")
            
            print("\nPer-Illusion Breakdown:")
            for illusion_type, stats in results.per_illusion_results.items():
                if stats['total'] > 0:
                    human_pct = stats['human_like'] / stats['total'] * 100
                    print(f"  {illusion_type}: {human_pct:.1f}% human-like ({stats['human_like']}/{stats['total']})")

if __name__ == "__main__":
    # Example usage
    test_suite = IllusionTestSuite()
    
    # Test with mock models
    human_like_model = MockAudioModel("Human-like Model", illusion_susceptible=True)
    objective_model = MockAudioModel("Objective Model", illusion_susceptible=False)
    
    # Run tests (limit to 10 for demo)
    results1 = test_suite.run_tests(human_like_model, max_tests=10)
    results2 = test_suite.run_tests(objective_model, max_tests=10)
    
    # Print summary
    test_suite.print_summary()
    
    # Save results
    test_suite.save_results("illusion_test_results.json")