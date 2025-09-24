"""
Quantum Feature Extraction Module for Medical Imaging
Implements quantum circuits for enhanced medical image analysis
"""

import numpy as np
from typing import List, Tuple, Optional, Dict, Any
import logging
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter
from qiskit.providers.aer import Aer
from qiskit.algorithms.optimizers import SPSA
from qiskit.circuit.library import RealAmplitudes, ZZFeatureMap
from qiskit_machine_learning.neural_networks import TwoLayerQNN
from qiskit_machine_learning.algorithms.classifiers import VQC
import torch
import torch.nn as nn


logger = logging.getLogger(__name__)


class QuantumFeatureExtractor:
    """
    Quantum circuit-based feature extractor for medical images
    """
    
    def __init__(self, num_qubits: int = 8, num_layers: int = 2):
        """
        Initialize quantum feature extractor
        
        Args:
            num_qubits: Number of qubits in the quantum circuit
            num_layers: Number of ansatz layers
        """
        self.num_qubits = num_qubits
        self.num_layers = num_layers
        self.backend = Aer.get_backend('qasm_simulator')
        
        # Create feature map and ansatz
        self.feature_map = ZZFeatureMap(feature_dimension=num_qubits, reps=1)
        self.ansatz = RealAmplitudes(num_qubits=num_qubits, reps=num_layers)
        
        # Initialize quantum neural network
        self._setup_quantum_nn()
        
        logger.info(f"Initialized QuantumFeatureExtractor with {num_qubits} qubits and {num_layers} layers")
    
    def _setup_quantum_nn(self):
        """Setup the quantum neural network"""
        try:
            # Create the quantum neural network
            self.qnn = TwoLayerQNN(
                num_qubits=self.num_qubits,
                feature_map=self.feature_map,
                ansatz=self.ansatz,
                quantum_instance=self.backend
            )
            
            # Initialize optimizer
            self.optimizer = SPSA(maxiter=100)
            
        except Exception as e:
            logger.error(f"Error setting up quantum neural network: {str(e)}")
            raise
    
    def create_quantum_convolution_circuit(self, input_size: int) -> QuantumCircuit:
        """
        Create a quantum convolution circuit for medical image processing
        
        Args:
            input_size: Size of the input feature vector
            
        Returns:
            QuantumCircuit for convolution operations
        """
        # Create quantum and classical registers
        qr = QuantumRegister(self.num_qubits, 'q')
        cr = ClassicalRegister(self.num_qubits, 'c')
        qc = QuantumCircuit(qr, cr)
        
        # Create parameterized gates for feature encoding
        params = [Parameter(f'theta_{i}') for i in range(input_size)]
        
        # Encode classical data into quantum states
        for i in range(min(input_size, self.num_qubits)):
            qc.ry(params[i], qr[i])
        
        # Apply entangling gates for feature correlation
        for i in range(self.num_qubits - 1):
            qc.cx(qr[i], qr[i + 1])
        
        # Apply variational layers
        for layer in range(self.num_layers):
            for i in range(self.num_qubits):
                qc.ry(Parameter(f'var_{layer}_{i}'), qr[i])
            
            # Entangling layer
            for i in range(0, self.num_qubits - 1, 2):
                qc.cx(qr[i], qr[i + 1])
        
        # Measurement
        qc.measure_all()
        
        return qc
    
    def quantum_uncertainty_quantification(self, features: np.ndarray, num_shots: int = 1024) -> Dict[str, float]:
        """
        Perform quantum uncertainty quantification for medical diagnosis confidence
        
        Args:
            features: Input feature vector
            num_shots: Number of quantum circuit executions
            
        Returns:
            Dictionary with uncertainty metrics
        """
        try:
            # Create uncertainty quantification circuit
            qc = self._create_uncertainty_circuit(features)
            
            # Execute circuit multiple times
            job = self.backend.run(qc, shots=num_shots)
            result = job.result()
            counts = result.get_counts()
            
            # Calculate uncertainty metrics
            total_shots = sum(counts.values())
            probabilities = {state: count/total_shots for state, count in counts.items()}
            
            # Shannon entropy as uncertainty measure
            entropy = -sum(p * np.log2(p) for p in probabilities.values() if p > 0)
            
            # Quantum variance
            expectation_values = [self._calculate_expectation_value(state, prob) 
                                for state, prob in probabilities.items()]
            mean_expectation = sum(expectation_values)
            variance = sum((ev - mean_expectation)**2 * prob 
                          for ev, prob in zip(expectation_values, probabilities.values()))
            
            return {
                'entropy': entropy,
                'variance': variance,
                'confidence': 1.0 - entropy / np.log2(len(probabilities)),
                'quantum_uncertainty': np.sqrt(variance)
            }
            
        except Exception as e:
            logger.error(f"Error in quantum uncertainty quantification: {str(e)}")
            return {'entropy': 0.0, 'variance': 0.0, 'confidence': 0.5, 'quantum_uncertainty': 1.0}
    
    def _create_uncertainty_circuit(self, features: np.ndarray) -> QuantumCircuit:
        """Create circuit for uncertainty quantification"""
        qr = QuantumRegister(self.num_qubits)
        cr = ClassicalRegister(self.num_qubits)
        qc = QuantumCircuit(qr, cr)
        
        # Encode features with uncertainty
        for i, feature in enumerate(features[:self.num_qubits]):
            # Add Gaussian noise to represent uncertainty
            noise_factor = 0.1 * np.random.normal()
            qc.ry(feature + noise_factor, qr[i])
        
        # Apply Hadamard gates for superposition
        for i in range(self.num_qubits):
            qc.h(qr[i])
        
        # Entanglement for correlation
        for i in range(self.num_qubits - 1):
            qc.cx(qr[i], qr[i + 1])
        
        qc.measure_all()
        return qc
    
    def _calculate_expectation_value(self, state: str, probability: float) -> float:
        """Calculate expectation value for a given quantum state"""
        # Convert binary string to expectation value
        bit_sum = sum(int(bit) for bit in state)
        return bit_sum / len(state) * probability
    
    def extract_quantum_features(self, image_features: np.ndarray) -> np.ndarray:
        """
        Extract quantum-enhanced features from classical image features
        
        Args:
            image_features: Classical feature vector from medical image
            
        Returns:
            Quantum-enhanced feature vector
        """
        try:
            # Normalize features for quantum encoding
            normalized_features = self._normalize_for_quantum(image_features)
            
            # Apply quantum feature map
            quantum_features = []
            
            # Process features in batches fitting quantum register size
            batch_size = self.num_qubits
            for i in range(0, len(normalized_features), batch_size):
                batch = normalized_features[i:i + batch_size]
                
                # Pad batch if necessary
                if len(batch) < batch_size:
                    batch = np.pad(batch, (0, batch_size - len(batch)), 'constant')
                
                # Create and execute quantum circuit
                qc = self.create_quantum_convolution_circuit(len(batch))
                
                # Bind parameters and execute
                param_values = dict(zip([p.name for p in qc.parameters], batch))
                bound_qc = qc.bind_parameters(param_values)
                
                # Execute and extract features
                job = self.backend.run(bound_qc, shots=1024)
                result = job.result()
                counts = result.get_counts()
                
                # Convert quantum measurements to features
                feature_vector = self._counts_to_features(counts)
                quantum_features.extend(feature_vector)
            
            return np.array(quantum_features[:len(image_features)])  # Match original size
            
        except Exception as e:
            logger.error(f"Error extracting quantum features: {str(e)}")
            return image_features  # Fallback to classical features
    
    def _normalize_for_quantum(self, features: np.ndarray) -> np.ndarray:
        """Normalize features for quantum encoding (0 to π range)"""
        # Min-max normalization to [0, π] range
        min_val, max_val = features.min(), features.max()
        if max_val > min_val:
            normalized = (features - min_val) / (max_val - min_val) * np.pi
        else:
            normalized = np.zeros_like(features)
        return normalized
    
    def _counts_to_features(self, counts: Dict[str, int]) -> List[float]:
        """Convert quantum measurement counts to feature vector"""
        total_shots = sum(counts.values())
        
        # Create feature vector from measurement probabilities
        features = []
        for state, count in counts.items():
            probability = count / total_shots
            # Convert binary state to continuous feature
            bit_pattern = [int(bit) for bit in state]
            feature_value = sum(bit * (2**i) for i, bit in enumerate(reversed(bit_pattern)))
            features.append(feature_value * probability)
        
        return features[:self.num_qubits]  # Limit to quantum register size


class HybridQuantumClassicalNetwork(nn.Module):
    """
    Hybrid quantum-classical neural network for medical image analysis
    """
    
    def __init__(self, classical_input_size: int, quantum_qubits: int = 8, num_classes: int = 10):
        """
        Initialize hybrid network
        
        Args:
            classical_input_size: Size of classical input features
            quantum_qubits: Number of quantum qubits
            num_classes: Number of output classes
        """
        super().__init__()
        
        self.classical_input_size = classical_input_size
        self.quantum_qubits = quantum_qubits
        self.num_classes = num_classes
        
        # Classical preprocessing layers
        self.classical_layers = nn.Sequential(
            nn.Linear(classical_input_size, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, quantum_qubits)  # Reduce to quantum input size
        )
        
        # Quantum feature extractor
        self.quantum_extractor = QuantumFeatureExtractor(
            num_qubits=quantum_qubits, 
            num_layers=2
        )
        
        # Classical post-processing layers
        self.output_layers = nn.Sequential(
            nn.Linear(quantum_qubits, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )
        
        logger.info(f"Initialized HybridQuantumClassicalNetwork with {quantum_qubits} qubits")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through hybrid network
        
        Args:
            x: Input tensor
            
        Returns:
            Output predictions
        """
        # Classical preprocessing
        classical_features = self.classical_layers(x)
        
        # Convert to numpy for quantum processing
        quantum_input = classical_features.detach().cpu().numpy()
        
        # Quantum feature extraction
        quantum_features_list = []
        for sample in quantum_input:
            quantum_features = self.quantum_extractor.extract_quantum_features(sample)
            quantum_features_list.append(quantum_features)
        
        # Convert back to tensor
        quantum_tensor = torch.tensor(
            np.array(quantum_features_list), 
            dtype=torch.float32, 
            device=x.device
        )
        
        # Classical post-processing
        output = self.output_layers(quantum_tensor)
        
        return output
    
    def get_quantum_uncertainty(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Get quantum uncertainty measures for predictions
        
        Args:
            x: Input tensor
            
        Returns:
            Dictionary with uncertainty metrics
        """
        classical_features = self.classical_layers(x)
        quantum_input = classical_features.detach().cpu().numpy()
        
        uncertainties = []
        for sample in quantum_input:
            uncertainty = self.quantum_extractor.quantum_uncertainty_quantification(sample)
            uncertainties.append(uncertainty)
        
        # Convert to tensors
        uncertainty_dict = {}
        for key in uncertainties[0].keys():
            values = [u[key] for u in uncertainties]
            uncertainty_dict[key] = torch.tensor(values, device=x.device)
        
        return uncertainty_dict


class QuantumMedicalImageProcessor:
    """
    Main processor for quantum-enhanced medical image analysis
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize quantum medical image processor
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.quantum_extractor = QuantumFeatureExtractor(
            num_qubits=config.get('quantum_qubits', 8),
            num_layers=config.get('quantum_layers', 2)
        )
        
        logger.info("Initialized QuantumMedicalImageProcessor")
    
    def process_medical_image(self, image_features: np.ndarray, 
                            patient_context: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Process medical image with quantum enhancement
        
        Args:
            image_features: Classical image features
            patient_context: Optional patient context information
            
        Returns:
            Quantum-enhanced analysis results
        """
        try:
            # Extract quantum features
            quantum_features = self.quantum_extractor.extract_quantum_features(image_features)
            
            # Calculate quantum uncertainty
            uncertainty_metrics = self.quantum_extractor.quantum_uncertainty_quantification(
                quantum_features
            )
            
            # Combine with patient context if available
            if patient_context:
                uncertainty_metrics['context_confidence'] = self._calculate_context_confidence(
                    patient_context
                )
            
            return {
                'quantum_features': quantum_features,
                'classical_features': image_features,
                'uncertainty_metrics': uncertainty_metrics,
                'processing_timestamp': np.datetime64('now'),
                'quantum_enhanced': True
            }
            
        except Exception as e:
            logger.error(f"Error processing medical image: {str(e)}")
            return {
                'quantum_features': image_features,
                'classical_features': image_features,
                'uncertainty_metrics': {'confidence': 0.5},
                'processing_timestamp': np.datetime64('now'),
                'quantum_enhanced': False,
                'error': str(e)
            }
    
    def _calculate_context_confidence(self, patient_context: Dict) -> float:
        """Calculate confidence based on patient context"""
        # Simple heuristic - can be enhanced with ML models
        base_confidence = 0.7
        
        # Adjust based on available context
        if 'age' in patient_context:
            base_confidence += 0.05
        if 'medical_history' in patient_context:
            base_confidence += 0.1
        if 'symptoms' in patient_context:
            base_confidence += 0.1
        
        return min(base_confidence, 1.0)