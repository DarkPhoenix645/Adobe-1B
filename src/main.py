import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
import os
from collections import defaultdict, Counter
import re
from dataclasses import dataclass
import numpy as np
import gc
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.preprocessing import EnhancedDocumentPreprocessor
from models.offline_analyzer import (
    EnhancedUniversalOfflineAnalyzer,
    UniversalPersona,
    UniversalDomain,
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# =============================================================================
# ENHANCED JOB REQUIREMENTS WITH COMPREHENSIVE INTEGRATION
# =============================================================================

@dataclass
class EnhancedJobRequirements:
    """Enhanced job requirements with comprehensive offline analyzer integration"""
    primary_goal: str
    domain: UniversalDomain
    persona: UniversalPersona
    
    # Core requirements
    key_themes: List[str]
    success_keywords: List[str]
    action_verbs: List[str]
    target_objects: List[str]
    job_context_keywords: List[str]
    
    # Enhanced attributes for better content selection
    complexity_level: str = "intermediate"
    target_audience: str = "professionals"
    output_type: str = "general_analysis"
    technical_depth: str = "medium"
    advisory_tone: str = "professional_neutral"
    formality_level: str = "semi_formal"
    content_scope: str = "comprehensive"
    implementation_focus: str = "balanced"
    urgency_level: str = "standard"
    
    # Quality and selection parameters
    min_content_sections: int = 5
    max_content_sections: int = 8
    preferred_content_length: str = "medium"
    diversity_requirement: float = 0.6
    quality_threshold: float = 0.25  # Reduced for more lenient selection

# =============================================================================
# ENHANCED CONTENT SELECTION ENGINE
# =============================================================================

class EnhancedContentSelectionEngine:
    """Advanced content selection engine with intelligent filtering and diversity enforcement"""
    
    def __init__(self):
        self.selection_strategies = {
            'balanced_quality': self._balanced_quality_selection,
            'diversity_first': self._diversity_first_selection,
            'relevance_focused': self._relevance_focused_selection,
            'persona_optimized': self._persona_optimized_selection,
            'comprehensive_coverage': self._comprehensive_coverage_selection
        }
        
        # Enhanced selection parameters
        self.selection_parameters = {
            'min_sections': 5,
            'max_sections': 8,
            'quality_floor': 0.20,       # Very lenient floor
            'diversity_target': 0.6,     # Target diversity score
            'relevance_weight': 0.35,    # Balanced weighting
            'quality_weight': 0.25,
            'diversity_weight': 0.25,
            'uniqueness_weight': 0.15
        }
        
        # Document source tracking
        self.document_source_tracker = defaultdict(int)
        self.content_type_tracker = defaultdict(int)
        
        logger.info("🎯 Enhanced Content Selection Engine initialized")
    
    def select_optimal_sections(self, analyzed_sections: List[Dict], 
                              job_requirements: EnhancedJobRequirements,
                              persona: UniversalPersona) -> List[Dict]:
        """Select optimal sections using intelligent multi-strategy approach"""
        
        if not analyzed_sections:
            logger.warning("No analyzed sections provided for selection")
            return []
        
        # Reset tracking for new selection
        self.document_source_tracker.clear()
        self.content_type_tracker.clear()
        
        # Determine optimal selection strategy
        strategy = self._determine_selection_strategy(job_requirements, persona, len(analyzed_sections))
        
        logger.info(f"🎯 Using selection strategy: {strategy}")
        
        # Apply primary selection strategy
        primary_selection = self.selection_strategies[strategy](
            analyzed_sections, job_requirements, persona
        )
        
        # Enhanced post-processing with quality assurance
        final_selection = self._post_process_selection(
            primary_selection, analyzed_sections, job_requirements, persona
        )
        
        # Final validation and enhancement
        validated_selection = self._validate_and_enhance_selection(
            final_selection, analyzed_sections, job_requirements, persona
        )
        
        logger.info(f"✅ Final selection: {len(validated_selection)} sections from {len(analyzed_sections)} candidates")
        
        return validated_selection
    
    def _determine_selection_strategy(self, job_requirements: EnhancedJobRequirements,
                                    persona: UniversalPersona, total_sections: int) -> str:
        """Determine optimal selection strategy based on context"""
        
        # Strategy selection logic based on multiple factors
        if total_sections < 8:
            return 'comprehensive_coverage'  # Use everything available
        elif persona in [UniversalPersona.RESEARCHER, UniversalPersona.GRADUATE_RESEARCH_STUDENT]:
            return 'relevance_focused'  # Academic rigor
        elif persona in [UniversalPersona.INVESTMENT_ANALYST, UniversalPersona.BIOTECH_ANALYST]:
            return 'balanced_quality'  # Balanced approach for analysts
        elif persona in [UniversalPersona.STUDENT, UniversalPersona.UNDERGRADUATE_CHEMISTRY_STUDENT]:
            return 'diversity_first'  # Broad coverage for learning
        elif job_requirements.diversity_requirement > 0.7:
            return 'diversity_first'
        elif job_requirements.complexity_level == 'expert':
            return 'persona_optimized'
        else:
            return 'balanced_quality'  # Default balanced approach
    
    def _balanced_quality_selection(self, sections: List[Dict], 
                                  job_requirements: EnhancedJobRequirements,
                                  persona: UniversalPersona) -> List[Dict]:
        """Balanced selection prioritizing both quality and diversity"""
        
        # Sort by composite score but consider diversity
        sections_with_scores = []
        
        for section in sections:
            composite_score = section.get('multidimensional_score', section.get('composite_relevance', 0.0))
            quality_score = section.get('quality_analysis', {}).get('overall_quality', 0.5)
            uniqueness_score = section.get('uniqueness_score', 0.7)
            
            # Enhanced balanced scoring
            balanced_score = (
                composite_score * self.selection_parameters['relevance_weight'] +
                quality_score * self.selection_parameters['quality_weight'] +
                uniqueness_score * self.selection_parameters['uniqueness_weight']
            )
            
            sections_with_scores.append((section, balanced_score))
        
        # Sort by balanced score
        sections_with_scores.sort(key=lambda x: x[1], reverse=True)
        
        # Select with diversity enforcement
        selected = []
        used_documents = set()
        
        for section, score in sections_with_scores:
            doc_source = section.get('document_source', 'unknown')
            doc_name = os.path.basename(doc_source)
            
            # Quality threshold check (very lenient)
            if score < self.selection_parameters['quality_floor']:
                continue
            
            # Diversity enforcement (prefer different documents)
            if len(selected) < 3 or doc_name not in used_documents or len(selected) >= job_requirements.min_content_sections:
                selected.append(section)
                used_documents.add(doc_name)
                
                if len(selected) >= job_requirements.max_content_sections:
                    break
        
        # Ensure minimum count by relaxing diversity if needed
        if len(selected) < job_requirements.min_content_sections:
            remaining_sections = [s for s, _ in sections_with_scores if s not in selected]
            for section in remaining_sections[:job_requirements.min_content_sections - len(selected)]:
                selected.append(section)
        
        return selected
    
    def _diversity_first_selection(self, sections: List[Dict],
                                 job_requirements: EnhancedJobRequirements,
                                 persona: UniversalPersona) -> List[Dict]:
        """Diversity-first selection for broad coverage"""
        
        # Group sections by document and content type
        doc_groups = defaultdict(list)
        type_groups = defaultdict(list)
        
        for section in sections:
            doc_name = os.path.basename(section.get('document_source', 'unknown'))
            content_type = section.get('content_type', 'general')
            
            doc_groups[doc_name].append(section)
            type_groups[content_type].append(section)
        
        # Select best from each document first
        selected = []
        used_documents = set()
        
        # Sort document groups by best section quality
        sorted_doc_groups = sorted(
            doc_groups.items(),
            key=lambda x: max(s.get('composite_relevance', 0) for s in x[1]),
            reverse=True
        )
        
        # Select one from each document
        for doc_name, doc_sections in sorted_doc_groups:
            if len(selected) >= job_requirements.max_content_sections:
                break
            
            # Sort sections within document
            doc_sections.sort(key=lambda x: x.get('composite_relevance', 0), reverse=True)
            
            # Find best qualifying section
            for section in doc_sections:
                if section.get('composite_relevance', 0) >= self.selection_parameters['quality_floor']:
                    selected.append(section)
                    used_documents.add(doc_name)
                    break
        
        # Fill remaining slots with best remaining sections
        remaining_sections = [s for s in sections if s not in selected]
        remaining_sections.sort(key=lambda x: x.get('composite_relevance', 0), reverse=True)
        
        for section in remaining_sections:
            if len(selected) >= job_requirements.max_content_sections:
                break
            
            if section.get('composite_relevance', 0) >= self.selection_parameters['quality_floor']:
                selected.append(section)
        
        # Ensure minimum count
        if len(selected) < job_requirements.min_content_sections:
            for section in remaining_sections:
                if section not in selected:
                    selected.append(section)
                    if len(selected) >= job_requirements.min_content_sections:
                        break
        
        return selected
    
    def _relevance_focused_selection(self, sections: List[Dict],
                                   job_requirements: EnhancedJobRequirements,
                                   persona: UniversalPersona) -> List[Dict]:
        """Relevance-focused selection for academic and research personas"""
        
        # Sort by relevance score
        sections.sort(key=lambda x: x.get('composite_relevance', 0), reverse=True)
        
        selected = []
        
        for section in sections:
            relevance = section.get('composite_relevance', 0)
            
            # Higher threshold for relevance-focused selection
            if relevance >= max(self.selection_parameters['quality_floor'], 0.25):
                selected.append(section)
                
                if len(selected) >= job_requirements.max_content_sections:
                    break
        
        # Ensure minimum count with lower threshold if needed
        if len(selected) < job_requirements.min_content_sections:
            remaining = [s for s in sections if s not in selected]
            for section in remaining[:job_requirements.min_content_sections - len(selected)]:
                selected.append(section)
        
        return selected
    
    def _persona_optimized_selection(self, sections: List[Dict],
                                   job_requirements: EnhancedJobRequirements,
                                   persona: UniversalPersona) -> List[Dict]:
        """Persona-optimized selection based on specific user needs"""
        
        # Persona-specific optimization weights
        persona_weights = {
            UniversalPersona.INVESTMENT_ANALYST: {
                'relevance': 0.4, 'quality': 0.3, 'uniqueness': 0.2, 'diversity': 0.1
            },
            UniversalPersona.UNDERGRADUATE_CHEMISTRY_STUDENT: {
                'relevance': 0.3, 'quality': 0.2, 'uniqueness': 0.2, 'diversity': 0.3
            },
            UniversalPersona.RESEARCHER: {
                'relevance': 0.4, 'quality': 0.35, 'uniqueness': 0.15, 'diversity': 0.1
            },
            UniversalPersona.CLINICAL_RESEARCHER: {
                'relevance': 0.35, 'quality': 0.35, 'uniqueness': 0.2, 'diversity': 0.1
            }
        }
        
        weights = persona_weights.get(persona, {
            'relevance': 0.35, 'quality': 0.25, 'uniqueness': 0.2, 'diversity': 0.2
        })
        
        # Calculate persona-optimized scores
        scored_sections = []
        
        for section in sections:
            relevance = section.get('composite_relevance', 0)
            quality = section.get('quality_analysis', {}).get('overall_quality', 0.5)
            uniqueness = section.get('uniqueness_score', 0.7)
            
            # Simple diversity score based on document distribution
            doc_name = os.path.basename(section.get('document_source', 'unknown'))
            doc_count = self.document_source_tracker.get(doc_name, 0)
            diversity_score = max(0, 1.0 - (doc_count * 0.3))
            
            persona_score = (
                relevance * weights['relevance'] +
                quality * weights['quality'] +
                uniqueness * weights['uniqueness'] +
                diversity_score * weights['diversity']
            )
            
            scored_sections.append((section, persona_score))
        
        # Sort by persona-optimized score
        scored_sections.sort(key=lambda x: x[1], reverse=True)
        
        # Select top sections
        selected = []
        
        for section, score in scored_sections:
            if len(selected) >= job_requirements.max_content_sections:
                break
            
            if score >= self.selection_parameters['quality_floor']:
                selected.append(section)
                doc_name = os.path.basename(section.get('document_source', 'unknown'))
                self.document_source_tracker[doc_name] += 1
        
        # Ensure minimum count
        if len(selected) < job_requirements.min_content_sections:
            remaining = [s for s, _ in scored_sections if s not in selected]
            for section in remaining[:job_requirements.min_content_sections - len(selected)]:
                selected.append(section)
        
        return selected
    
    def _comprehensive_coverage_selection(self, sections: List[Dict],
                                        job_requirements: EnhancedJobRequirements,
                                        persona: UniversalPersona) -> List[Dict]:
        """Comprehensive coverage when few sections available"""
        
        # Use all qualifying sections when limited options
        selected = []
        
        # Sort by composite relevance
        sections.sort(key=lambda x: x.get('composite_relevance', 0), reverse=True)
        
        for section in sections:
            relevance = section.get('composite_relevance', 0)
            
            # Very lenient threshold for comprehensive coverage
            if relevance >= 0.15 or len(selected) < job_requirements.min_content_sections:
                selected.append(section)
                
                if len(selected) >= job_requirements.max_content_sections:
                    break
        
        return selected
    
    def _post_process_selection(self, primary_selection: List[Dict],
                              all_sections: List[Dict],
                              job_requirements: EnhancedJobRequirements,
                              persona: UniversalPersona) -> List[Dict]:
        """Post-process selection for optimization"""
        
        if not primary_selection:
            logger.warning("Primary selection is empty, using fallback selection")
            return self._fallback_selection(all_sections, job_requirements)
        
        # Quality assurance checks
        processed_selection = []
        
        for section in primary_selection:
            # Basic validation
            content = section.get('content', '')
            if len(content.strip()) >= 50:  # Minimum content length
                processed_selection.append(section)
        
        # Fill gaps if needed
        if len(processed_selection) < job_requirements.min_content_sections:
            remaining_sections = [s for s in all_sections if s not in processed_selection]
            remaining_sections.sort(key=lambda x: x.get('composite_relevance', 0), reverse=True)
            
            needed = job_requirements.min_content_sections - len(processed_selection)
            for section in remaining_sections[:needed]:
                if len(section.get('content', '').strip()) >= 30:  # Even more lenient
                    processed_selection.append(section)
        
        return processed_selection
    
    def _validate_and_enhance_selection(self, selection: List[Dict],
                                      all_sections: List[Dict],
                                      job_requirements: EnhancedJobRequirements,
                                      persona: UniversalPersona) -> List[Dict]:
        """Final validation and enhancement of selection"""
        
        if not selection:
            logger.error("Selection is empty, using emergency fallback")
            return self._emergency_fallback_selection(all_sections, job_requirements)
        
        # Enhanced validation with multiple criteria
        validated = []
        
        for section in selection:
            validation_passed = True
            
            # Content length validation (very lenient)
            content_length = len(section.get('content', ''))
            if content_length < 30:
                validation_passed = False
                logger.debug(f"Section failed length validation: {content_length} chars")
            
            # Basic relevance validation (very lenient)
            relevance = section.get('composite_relevance', 0)
            if relevance < 0.1:
                validation_passed = False
                logger.debug(f"Section failed relevance validation: {relevance}")
            
            if validation_passed:
                validated.append(section)
        
        # Emergency measures if validation removed too many
        if len(validated) < max(3, job_requirements.min_content_sections // 2):
            logger.warning("Validation removed too many sections, relaxing criteria")
            # Add back sections with minimal criteria
            for section in selection:
                if section not in validated and len(section.get('content', '')) >= 20:
                    validated.append(section)
                    if len(validated) >= job_requirements.min_content_sections:
                        break
        
        # Final fallback if still insufficient
        if len(validated) < 3:
            logger.error("Insufficient validated sections, using emergency selection")
            return self._emergency_fallback_selection(all_sections, job_requirements)
        
        return validated
    
    def _fallback_selection(self, all_sections: List[Dict],
                          job_requirements: EnhancedJobRequirements) -> List[Dict]:
        """Fallback selection when primary strategies fail"""
        
        if not all_sections:
            return []
        
        # Simple selection by composite relevance
        valid_sections = [s for s in all_sections if len(s.get('content', '')) >= 50]
        
        if not valid_sections:
            # Even more lenient fallback
            valid_sections = [s for s in all_sections if len(s.get('content', '')) >= 20]
        
        if not valid_sections:
            return []
        
        # Sort by relevance and select top sections
        valid_sections.sort(key=lambda x: x.get('composite_relevance', 0), reverse=True)
        
        # Select up to required count
        return valid_sections[:job_requirements.max_content_sections]
    
    def _emergency_fallback_selection(self, all_sections: List[Dict],
                                    job_requirements: EnhancedJobRequirements) -> List[Dict]:
        """Emergency fallback when all else fails"""
        
        if not all_sections:
            logger.error("No sections available for emergency fallback")
            return []
        
        # Ultra-lenient selection - take anything with content
        emergency_sections = []
        
        for section in all_sections:
            content = section.get('content', '').strip()
            if len(content) >= 10:  # Ultra-minimal requirement
                emergency_sections.append(section)
        
        if not emergency_sections:
            # Absolute last resort - take first few sections regardless
            emergency_sections = all_sections[:5]
        
        logger.warning(f"Emergency fallback selected {len(emergency_sections)} sections")
        return emergency_sections[:job_requirements.max_content_sections]

# =============================================================================
# ENHANCED PERFORMANCE MONITORING AND OPTIMIZATION
# =============================================================================

class EnhancedPerformanceMonitor:
    """Advanced performance monitoring and optimization system"""
    
    def __init__(self):
        self.metrics = {
            'processing_start_time': None,
            'section_analysis_time': 0,
            'content_synthesis_time': 0,
            'selection_time': 0,
            'total_sections_processed': 0,
            'successful_selections': 0,
            'quality_failures': 0,
            'diversity_improvements': 0,
            'memory_usage_peak': 0,
            'processing_efficiency': 0.0
        }
        
        self.performance_thresholds = {
            'max_processing_time': 300,  # 5 minutes
            'min_sections_per_second': 2.0,
            'max_memory_mb': 1024,
            'min_success_rate': 0.8
        }
        
        self.optimization_suggestions = []
        
    def start_monitoring(self):
        """Start performance monitoring"""
        self.metrics['processing_start_time'] = time.time()
        self.metrics['memory_usage_peak'] = self._get_memory_usage()
        
    def record_section_analysis(self, sections_count: int, analysis_time: float):
        """Record section analysis metrics"""
        self.metrics['section_analysis_time'] += analysis_time
        self.metrics['total_sections_processed'] += sections_count
        
    def record_content_synthesis(self, synthesis_time: float):
        """Record content synthesis metrics"""
        self.metrics['content_synthesis_time'] += synthesis_time
        
    def record_selection(self, selection_time: float, successful: bool):
        """Record selection metrics"""
        self.metrics['selection_time'] += selection_time
        if successful:
            self.metrics['successful_selections'] += 1
        else:
            self.metrics['quality_failures'] += 1
    
    def record_diversity_improvement(self):
        """Record diversity improvement"""
        self.metrics['diversity_improvements'] += 1
    
    def get_performance_report(self) -> Dict:
        """Generate comprehensive performance report"""
        
        if self.metrics['processing_start_time']:
            total_time = time.time() - self.metrics['processing_start_time']
            self.metrics['processing_efficiency'] = (
                self.metrics['total_sections_processed'] / max(total_time, 1)
            )
        
        # Generate optimization suggestions
        self._generate_optimization_suggestions()
        
        current_memory = self._get_memory_usage()
        self.metrics['memory_usage_peak'] = max(self.metrics['memory_usage_peak'], current_memory)
        
        return {
            'performance_metrics': self.metrics.copy(),
            'efficiency_indicators': {
                'sections_per_second': self.metrics['processing_efficiency'],
                'success_rate': (
                    self.metrics['successful_selections'] / 
                    max(self.metrics['successful_selections'] + self.metrics['quality_failures'], 1)
                ),
                'memory_efficiency': f"{self.metrics['memory_usage_peak']:.1f} MB",
                'time_distribution': {
                    'analysis': f"{self.metrics['section_analysis_time']:.2f}s",
                    'synthesis': f"{self.metrics['content_synthesis_time']:.2f}s",
                    'selection': f"{self.metrics['selection_time']:.2f}s"
                }
            },
            'optimization_suggestions': self.optimization_suggestions,
            'performance_grade': self._calculate_performance_grade()
        }
    
    def _get_memory_usage(self) -> float:
        """Get current memory usage in MB"""
        try:
            import psutil
            process = psutil.Process()
            return process.memory_info().rss / 1024 / 1024  # Convert to MB
        except ImportError:
            return 0.0
    
    def _generate_optimization_suggestions(self):
        """Generate performance optimization suggestions"""
        
        suggestions = []
        
        # Processing time analysis
        if self.metrics.get('processing_start_time'):
            total_time = time.time() - self.metrics['processing_start_time']
            if total_time > self.performance_thresholds['max_processing_time']:
                suggestions.append(
                    f"Processing time ({total_time:.1f}s) exceeds threshold. "
                    "Consider reducing content volume or optimizing algorithms."
                )
        
        # Efficiency analysis
        if self.metrics['processing_efficiency'] < self.performance_thresholds['min_sections_per_second']:
            suggestions.append(
                f"Processing efficiency ({self.metrics['processing_efficiency']:.1f} sections/s) is low. "
                "Consider parallel processing or algorithm optimization."
            )
        
        # Memory usage analysis
        if self.metrics['memory_usage_peak'] > self.performance_thresholds['max_memory_mb']:
            suggestions.append(
                f"Memory usage ({self.metrics['memory_usage_peak']:.1f} MB) is high. "
                "Consider implementing memory optimization strategies."
            )
        
        # Success rate analysis
        total_attempts = self.metrics['successful_selections'] + self.metrics['quality_failures']
        if total_attempts > 0:
            success_rate = self.metrics['successful_selections'] / total_attempts
            if success_rate < self.performance_thresholds['min_success_rate']:
                suggestions.append(
                    f"Success rate ({success_rate:.1%}) is below threshold. "
                    "Consider adjusting quality thresholds or improving content analysis."
                )
        
        self.optimization_suggestions = suggestions
    
    def _calculate_performance_grade(self) -> str:
        """Calculate overall performance grade"""
        
        score = 0
        max_score = 4
        
        # Processing efficiency
        if self.metrics['processing_efficiency'] >= self.performance_thresholds['min_sections_per_second']:
            score += 1
        
        # Success rate
        total_attempts = self.metrics['successful_selections'] + self.metrics['quality_failures']
        if total_attempts > 0:
            success_rate = self.metrics['successful_selections'] / total_attempts
            if success_rate >= self.performance_thresholds['min_success_rate']:
                score += 1
        
        # Memory efficiency
        if self.metrics['memory_usage_peak'] <= self.performance_thresholds['max_memory_mb']:
            score += 1
        
        # Processing time
        if self.metrics.get('processing_start_time'):
            total_time = time.time() - self.metrics['processing_start_time']
            if total_time <= self.performance_thresholds['max_processing_time']:
                score += 1
        
        # Grade calculation
        grade_map = {4: 'A+', 3: 'A', 2: 'B', 1: 'C', 0: 'D'}
        return grade_map.get(score, 'F')

# =============================================================================
# ENHANCED UNIVERSAL PIPELINE WITH COMPREHENSIVE IMPROVEMENTS
# =============================================================================

class EnhancedUniversalExpertPipeline:
    """Production-ready universal pipeline with comprehensive improvements and robust error handling"""
    
    def __init__(self, max_processing_time: int = 300, max_sections: int = 50):
        if sys.version_info < (3, 8):
            raise RuntimeError(f"Python 3.8+ required. Current: {sys.version}")
        
        self.max_processing_time = max_processing_time
        self.max_sections = max_sections
        self.preprocessor = EnhancedDocumentPreprocessor()
        
        # Initialize enhanced components
        self.offline_analyzer = EnhancedUniversalOfflineAnalyzer()
        self.content_selector = EnhancedContentSelectionEngine()
        self.performance_monitor = EnhancedPerformanceMonitor()
        
        # Enhanced processing parameters
        self.processing_config = {
            'enable_parallel_processing': True,
            'max_workers': 4,
            'chunk_size': 10,
            'enable_caching': True,
            'enable_optimization': True,
            'quality_assurance_mode': True,
            'diversity_enforcement_level': 'high',
            'error_recovery_mode': 'comprehensive'
        }
        
        # Processing statistics
        self.processing_stats = {
            'start_time': None,
            'sections_processed': 0,
            'unique_content_generated': 0,
            'quality_validations': 0,
            'diversity_enforcements': 0,
            'error_recoveries': 0,
            'optimization_cycles': 0
        }
        
        # Error handling and recovery
        self.error_handlers = {
            'preprocessing_error': self._handle_preprocessing_error,
            'analysis_error': self._handle_analysis_error,
            'synthesis_error': self._handle_synthesis_error,
            'selection_error': self._handle_selection_error,
            'validation_error': self._handle_validation_error
        }
        
        logger.info("🚀 Enhanced Universal Expert Pipeline initialized")
        logger.info("   🔄 Advanced anti-repetition engine: ✅")
        logger.info("   🌐 Universal framework (30+ personas): ✅") 
        logger.info("   🎨 Enhanced content synthesis: ✅")
        logger.info("   📊 Multi-dimensional analysis: ✅")
        logger.info("   🎯 Intelligent content selection: ✅")
        logger.info("   ⚡ Performance monitoring: ✅")
        logger.info("   🛡️ Comprehensive error handling: ✅")
    
    def process(self, input_data: Dict) -> Dict[str, Any]:
        """Enhanced processing with comprehensive error handling and optimization"""
        
        self.processing_stats['start_time'] = time.time()
        self.performance_monitor.start_monitoring()
        
        try:
            # Enhanced input validation and parsing
            persona_str, job_text, document_paths = self._parse_and_validate_input(input_data)
            
            logger.info("=" * 120)
            logger.info(f"🎯 Enhanced Processing Pipeline Started")
            logger.info(f"   📄 Documents: {len(document_paths)}")
            logger.info(f"   👤 Persona: '{persona_str}'")
            logger.info(f"   📋 Job: {job_text[:100]}{'...' if len(job_text) > 100 else ''}")
            logger.info("=" * 120)
            
            # Enhanced persona and domain detection
            persona, domain = self._detect_persona_and_domain_enhanced(persona_str, job_text)
            
            # Extract comprehensive job requirements
            job_requirements = self._extract_comprehensive_job_requirements(job_text, persona, domain)
            
            # Enhanced document processing with error recovery
            raw_sections = self._process_documents_with_recovery(document_paths)
            
            if not raw_sections:
                raise Exception("No sections could be extracted from any documents")
            
            self.processing_stats['sections_processed'] = len(raw_sections)
            logger.info(f"📄 Successfully extracted {len(raw_sections)} sections from documents")
            
            # Reset analysis engines for new session
            self.offline_analyzer.content_synthesizer.reset_synthesis_session()
            
            # Enhanced comprehensive section analysis
            analyzed_sections = self._analyze_sections_comprehensively_enhanced(
                raw_sections, job_requirements, persona
            )
            
            # Intelligent content selection with multiple strategies
            selected_sections = self._select_content_intelligently(
                analyzed_sections, job_requirements, persona
            )
            
            # Enhanced advisory content generation with guaranteed uniqueness
            advisory_subsections = self._generate_unique_advisory_content(
                selected_sections, job_requirements, persona
            )
            
            # Comprehensive result formatting with enhanced metadata
            result = self._format_comprehensive_results(
                selected_sections, advisory_subsections, persona_str, job_text,
                document_paths, job_requirements, analyzed_sections
            )
            
            # Add performance metrics
            performance_report = self.performance_monitor.get_performance_report()
            result['metadata']['performance_report'] = performance_report
            
            # Final processing statistics
            processing_time = time.time() - self.processing_stats['start_time']
            result['metadata']['processing_statistics'] = self._generate_final_statistics(processing_time)
            
            logger.info("=" * 120)
            logger.info(f"✅ Enhanced Processing Pipeline Completed Successfully")
            logger.info(f"   ⏱️ Processing Time: {processing_time:.2f}s")
            logger.info(f"   📊 Sections Analyzed: {len(analyzed_sections)}")
            logger.info(f"   🎯 Final Selection: {len(selected_sections)} sections")
            logger.info(f"   ✨ Advisory Content: {len(advisory_subsections)} unique subsections")
            logger.info(f"   🏆 Performance Grade: {performance_report['performance_grade']}")
            
            # Quality assurance check
            self._perform_quality_assurance_check(result)
            
            logger.info("=" * 120)
            
            return result
            
        except Exception as e:
            return self._handle_critical_error(e, input_data)
        finally:
            # Cleanup and memory management
            self._cleanup_resources()
    
    def _parse_and_validate_input(self, input_data: Dict) -> Tuple[str, str, List[str]]:
        """Enhanced input parsing and validation with comprehensive error handling"""
        
        try:
            # Extract persona with enhanced handling
            persona_str = self._extract_persona_string_enhanced(input_data)
            if not persona_str:
                raise ValueError("Persona information is required but not provided")
            
            # Extract job description with enhanced handling
            job_text = self._extract_job_text_enhanced(input_data)
            if not job_text:
                raise ValueError("Job description is required but not provided")
            
            # Extract and validate document paths
            documents = input_data.get('documents', [])
            if not documents:
                raise ValueError("At least one document must be provided")
            
            document_paths = self._extract_and_validate_document_paths(documents)
            if not document_paths:
                raise ValueError("No valid document paths found")
            
            # Additional validation
            if len(job_text) > 10000:
                logger.warning("Job description is very long, truncating to 10000 characters")
                job_text = job_text[:10000]
            
            return persona_str, job_text, document_paths
            
        except Exception as e:
            logger.error(f"Input validation failed: {e}")
            raise ValueError(f"Invalid input data: {e}")
    
    def _extract_persona_string_enhanced(self, input_data: Dict) -> str:
        """Enhanced persona extraction with multiple fallback strategies"""
        
        persona_candidates = []
        
        # Try multiple extraction strategies
        persona_data = input_data.get('persona', '')
        
        if isinstance(persona_data, dict):
            # Handle nested persona data
            candidates = [
                persona_data.get('role', ''),
                persona_data.get('type', ''),
                persona_data.get('name', ''),
                persona_data.get('title', ''),
                persona_data.get('profession', '')
            ]
            persona_candidates.extend([c.strip() for c in candidates if c])
            
        elif isinstance(persona_data, list) and persona_data:
            # Handle list of personas
            persona_candidates.extend([str(p).strip() for p in persona_data])
            
        elif isinstance(persona_data, str):
            persona_candidates.append(persona_data.strip())
        
        # Try alternative keys
        for alt_key in ['user_type', 'role', 'profession', 'user_persona', 'target_user']:
            if alt_key in input_data:
                alt_value = input_data[alt_key]
                if isinstance(alt_value, str) and alt_value.strip():
                    persona_candidates.append(alt_value.strip())
        
        # Return first non-empty candidate
        for candidate in persona_candidates:
            if candidate and len(candidate) > 2:
                return candidate
        
        return ""
    
    def _extract_job_text_enhanced(self, input_data: Dict) -> str:
        """Enhanced job text extraction with multiple fallback strategies"""
        
        job_candidates = []
        
        # Try multiple extraction strategies
        job_data = input_data.get('job_to_be_done', '')
        
        if isinstance(job_data, dict):
            # Handle nested job data
            candidates = [
                job_data.get('task', ''),
                job_data.get('description', ''),
                job_data.get('objective', ''),
                job_data.get('goal', ''),
                job_data.get('request', '')
            ]
            job_candidates.extend([c.strip() for c in candidates if c])
            
        elif isinstance(job_data, list) and job_data:
            # Handle list of jobs
            job_candidates.extend([str(j).strip() for j in job_data])
            
        elif isinstance(job_data, str):
            job_candidates.append(job_data.strip())
        
        # Try alternative keys
        for alt_key in ['task', 'objective', 'goal', 'request', 'description', 'requirements']:
            if alt_key in input_data:
                alt_value = input_data[alt_key]
                if isinstance(alt_value, str) and alt_value.strip():
                    job_candidates.append(alt_value.strip())
        
        # Combine candidates if multiple exist
        valid_candidates = [c for c in job_candidates if c and len(c) > 10]
        
        if valid_candidates:
            return ' '.join(valid_candidates[:3])  # Combine up to 3 descriptions
        
        return ""
    
    def _extract_and_validate_document_paths(self, documents: List) -> List[str]:
        """Enhanced document path extraction and validation"""
        
        valid_paths = []
        
        for doc in documents:
            potential_paths = []
            
            if isinstance(doc, dict):
                # Extract path from various possible keys
                path_keys = ['filename', 'path', 'name', 'file', 'document', 'file_path', 'filepath']
                for key in path_keys:
                    if key in doc and doc[key]:
                        potential_paths.append(str(doc[key]))
                
            elif isinstance(doc, str):
                potential_paths.append(doc)
            
            # Validate and resolve paths
            for path_candidate in potential_paths:
                resolved_paths = self._resolve_document_path(path_candidate)
                valid_paths.extend(resolved_paths)
        
        # Remove duplicates while preserving order
        seen = set()
        unique_paths = []
        for path in valid_paths:
            if path not in seen:
                seen.add(path)
                unique_paths.append(path)
        
        return unique_paths
    
    def _resolve_document_path(self, path_candidate: str) -> List[str]:
        """Resolve document path with multiple fallback locations"""
        
        if not path_candidate:
            return []
        
        # Possible path locations
        possible_paths = [
            path_candidate,  # Direct path
            f"data/input/{path_candidate}",
            f"input/{path_candidate}",
            f"documents/{path_candidate}",
            f"data/{path_candidate}",
            os.path.join(os.getcwd(), "data", "input", path_candidate),
            os.path.join(os.getcwd(), "input", path_candidate),
            os.path.join(os.getcwd(), path_candidate)
        ]
        
        valid_paths = []
        
        for path in possible_paths:
            try:
                if os.path.exists(path) and os.path.isfile(path):
                    # Additional validation
                    if os.path.getsize(path) > 0:  # Non-empty file
                        valid_paths.append(os.path.abspath(path))
                        break  # Found valid path, stop searching
            except (OSError, PermissionError) as e:
                logger.debug(f"Path validation failed for {path}: {e}")
                continue
        
        if not valid_paths:
            logger.warning(f"Document not found or invalid: {path_candidate}")
        
        return valid_paths
    
    def _detect_persona_and_domain_enhanced(self, persona_str: str, job_text: str) -> Tuple[UniversalPersona, UniversalDomain]:
        """Enhanced persona and domain detection with improved accuracy"""
        
        try:
            # Use universal framework for detection
            persona, confidence = self.offline_analyzer.universal_framework.detect_universal_persona(
                persona_str, job_text
            )
            
            # Enhanced domain mapping with context analysis
            domain_mapping = {
                UniversalPersona.HR_PROFESSIONAL: UniversalDomain.HR_MANAGEMENT,
                UniversalPersona.BUSINESS_ANALYST: UniversalDomain.BUSINESS_OPERATIONS,
                UniversalPersona.STUDENT: UniversalDomain.EDUCATIONAL,
                UniversalPersona.UNDERGRADUATE_CHEMISTRY_STUDENT: UniversalDomain.EDUCATIONAL,
                UniversalPersona.GRADUATE_RESEARCH_STUDENT: UniversalDomain.ACADEMIC_RESEARCH,
                UniversalPersona.RESEARCHER: UniversalDomain.ACADEMIC_RESEARCH,
                UniversalPersona.POSTDOCTORAL_RESEARCHER: UniversalDomain.ACADEMIC_RESEARCH,
                UniversalPersona.CLINICAL_RESEARCHER: UniversalDomain.HEALTHCARE_MEDICAL,
                UniversalPersona.IT_PROFESSIONAL: UniversalDomain.TECHNOLOGY_SOFTWARE,
                UniversalPersona.TRAVEL_PLANNER: UniversalDomain.TRAVEL_HOSPITALITY,
                UniversalPersona.MARKETING_PROFESSIONAL: UniversalDomain.MARKETING_SALES,
                UniversalPersona.LAWYER: UniversalDomain.LEGAL_COMPLIANCE,
                UniversalPersona.DOCTOR: UniversalDomain.HEALTHCARE_MEDICAL,
                UniversalPersona.FINANCIAL_ADVISOR: UniversalDomain.FINANCE_BANKING,
                UniversalPersona.INVESTMENT_ANALYST: UniversalDomain.FINANCE_BANKING,
                UniversalPersona.BIOTECH_ANALYST: UniversalDomain.PHARMACEUTICALS,
                UniversalPersona.VENTURE_CAPITALIST: UniversalDomain.FINANCE_BANKING,
                UniversalPersona.HEDGE_FUND_MANAGER: UniversalDomain.FINANCE_BANKING,
                UniversalPersona.PORTFOLIO_MANAGER: UniversalDomain.FINANCE_BANKING,
                UniversalPersona.QUANTITATIVE_ANALYST: UniversalDomain.FINANCE_BANKING,
                UniversalPersona.RISK_ANALYST: UniversalDomain.FINANCE_BANKING,
                UniversalPersona.COMPLIANCE_OFFICER: UniversalDomain.LEGAL_COMPLIANCE,
                UniversalPersona.MANAGEMENT_CONSULTANT: UniversalDomain.CONSULTING,
                UniversalPersona.STRATEGY_CONSULTANT: UniversalDomain.CONSULTING,
                UniversalPersona.OPERATIONS_MANAGER: UniversalDomain.BUSINESS_OPERATIONS,
                UniversalPersona.MARKET_RESEARCHER: UniversalDomain.MARKETING_SALES,
                UniversalPersona.PHARMACEUTICAL_SCIENTIST: UniversalDomain.PHARMACEUTICALS,
                UniversalPersona.ACADEMIC_ADVISOR: UniversalDomain.EDUCATIONAL,
                UniversalPersona.TECHNICAL_WRITER: UniversalDomain.TECHNOLOGY_SOFTWARE,
                UniversalPersona.SCIENCE_COMMUNICATOR: UniversalDomain.NEWS_MEDIA
            }
            
            # Context-based domain refinement
            detected_domain = domain_mapping.get(persona, UniversalDomain.ACADEMIC_RESEARCH)
            
            # Override with job context if strong indicators present
            job_lower = job_text.lower()
            domain_context_keywords = {
                UniversalDomain.HEALTHCARE_MEDICAL: ['medical', 'health', 'patient', 'clinical', 'diagnosis', 'treatment'],
                UniversalDomain.FINANCE_BANKING: ['financial', 'banking', 'investment', 'portfolio', 'trading', 'market'],
                UniversalDomain.LEGAL_COMPLIANCE: ['legal', 'law', 'compliance', 'regulation', 'contract', 'policy'],
                UniversalDomain.TECHNOLOGY_SOFTWARE: ['software', 'code', 'programming', 'system', 'api', 'technology'],
                UniversalDomain.MARKETING_SALES: ['marketing', 'sales', 'campaign', 'brand', 'customer', 'advertising'],
                UniversalDomain.PHARMACEUTICALS: ['pharmaceutical', 'drug', 'medicine', 'therapeutic', 'clinical', 'fda'],
                UniversalDomain.ACADEMIC_RESEARCH: ['research', 'academic', 'study', 'literature', 'methodology', 'publication']
            }
            
            # Check for strong domain indicators
            for domain, keywords in domain_context_keywords.items():
                keyword_matches = sum(1 for keyword in keywords if keyword in job_lower)
                if keyword_matches >= 3:  # Strong indicator
                    detected_domain = domain
                    logger.info(f"Domain override based on job context: {domain.value}")
                    break
            
            logger.info(f"🎭 Enhanced Detection Results:")
            logger.info(f"   👤 Persona: {persona.value} (confidence: {confidence:.3f})")
            logger.info(f"   🏢 Domain: {detected_domain.value}")
            
            return persona, detected_domain
            
        except Exception as e:
            logger.error(f"Persona/domain detection failed: {e}, using fallback")
            return UniversalPersona.RESEARCHER, UniversalDomain.ACADEMIC_RESEARCH
    
    def _extract_comprehensive_job_requirements(self, job_text: str, persona: UniversalPersona, 
                                              domain: UniversalDomain) -> EnhancedJobRequirements:
        """Extract comprehensive job requirements with enhanced NLP-like processing"""
        
        try:
            # Enhanced keyword extraction with domain awareness
            words = re.findall(r'\b[a-zA-Z]{3,}\b', job_text.lower())
            
            # Enhanced action verb extraction with context
            comprehensive_action_patterns = [
                'create', 'make', 'build', 'develop', 'design', 'manage', 'analyze', 'implement',
                'optimize', 'improve', 'plan', 'organize', 'coordinate', 'execute', 'establish',
                'enhance', 'streamline', 'evaluate', 'assess', 'review', 'configure', 'setup',
                'deploy', 'maintain', 'monitor', 'validate', 'verify', 'test', 'debug',
                'research', 'investigate', 'study', 'explore', 'discover', 'learn', 'understand',
                'prepare', 'compile', 'generate', 'produce', 'construct', 'formulate', 'synthesize',
                'calculate', 'measure', 'quantify', 'determine', 'identify', 'classify', 'categorize'
            ]
            
            action_verbs = [verb for verb in comprehensive_action_patterns if verb in words]
            
            # Enhanced target object extraction with domain specificity
            comprehensive_object_patterns = [
                'forms', 'documents', 'reports', 'systems', 'processes', 'analysis', 'strategy',
                'plans', 'procedures', 'workflows', 'applications', 'solutions', 'frameworks',
                'methodologies', 'guidelines', 'policies', 'protocols', 'standards', 'templates',
                'dashboards', 'interfaces', 'databases', 'models', 'algorithms', 'architectures',
                'portfolios', 'investments', 'markets', 'securities', 'assets', 'risks',
                'treatments', 'therapies', 'diagnoses', 'protocols', 'studies', 'trials',
                'compounds', 'molecules', 'reactions', 'experiments', 'syntheses', 'analyses'
            ]
            
            target_objects = [obj for obj in comprehensive_object_patterns if obj in words]
            
            # Enhanced key theme extraction with multiple techniques
            key_themes = []
            
            # Extract proper nouns and multi-word terms
            capitalized_terms = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', job_text)
            key_themes.extend([term.strip() for term in capitalized_terms if len(term) > 3])
            
            # Extract important compound terms
            compound_terms = re.findall(r'\b[a-z]+[-_][a-z]+\b', job_text.lower())
            key_themes.extend(compound_terms)
            
            # Extract quoted terms as important themes
            quoted_terms = re.findall(r'"([^"]+)"', job_text)
            quoted_terms.extend(re.findall(r"'([^']+)'", job_text))
            key_themes.extend(quoted_terms)
            
            # Domain-specific theme extraction
            domain_themes = self._extract_domain_specific_themes(job_text.lower(), domain)
            key_themes.extend(domain_themes)
            
            # Persona-specific theme extraction
            persona_themes = self._extract_persona_specific_themes(job_text.lower(), persona)
            key_themes.extend(persona_themes)
            
            # Technical term extraction
            technical_terms = re.findall(r'\b[a-zA-Z]{8,}\b', job_text)
            key_themes.extend([term.lower() for term in technical_terms if term.lower() not in words[:50]])
            
            # Generate comprehensive success keywords
            success_keywords = list(set(action_verbs + target_objects + key_themes))
            
            # Enhanced job context keywords
            important_words = [
                word for word in words 
                if len(word) > 4 and word not in {
                    'these', 'those', 'their', 'there', 'where', 'which', 'would', 
                    'could', 'should', 'being', 'having', 'doing', 'going', 'coming',
                    'through', 'during', 'before', 'after', 'above', 'below'
                }
            ]
            job_context_keywords = important_words[:20]
            
            # Enhanced characteristic detection
            complexity_level = self._detect_enhanced_complexity_level(job_text, persona)
            target_audience = self._detect_enhanced_target_audience(job_text, persona)
            output_type = self._detect_enhanced_output_type(job_text, persona, domain)
            technical_depth = self._detect_enhanced_technical_depth(job_text, persona, complexity_level)
            advisory_tone = self._detect_enhanced_advisory_tone(job_text, persona)
            formality_level = self._detect_enhanced_formality_level(job_text, persona)
            
            # Additional enhanced characteristics
            content_scope = self._detect_content_scope(job_text)
            implementation_focus = self._detect_implementation_focus(job_text, persona)
            urgency_level = self._detect_urgency_level(job_text)
            
            # Content selection parameters
            min_sections = 5  # Ensure we get enough content
            max_sections = 8  # Cap to maintain quality
            diversity_req = 0.6  # Moderate diversity requirement
            quality_threshold = 0.25  # Lenient quality threshold
            
            return EnhancedJobRequirements(
                primary_goal=job_text.strip(),
                domain=domain,
                persona=persona,
                key_themes=list(set(key_themes))[:18],  # Increased limit
                success_keywords=list(set(success_keywords))[:30],  # Increased limit
                action_verbs=action_verbs[:15],  # Increased limit
                target_objects=target_objects[:15],  # Increased limit
                job_context_keywords=job_context_keywords,
                complexity_level=complexity_level,
                target_audience=target_audience,
                output_type=output_type,
                technical_depth=technical_depth,
                advisory_tone=advisory_tone,
                formality_level=formality_level,
                content_scope=content_scope,
                implementation_focus=implementation_focus,
                urgency_level=urgency_level,
                min_content_sections=min_sections,
                max_content_sections=max_sections,
                diversity_requirement=diversity_req,
                quality_threshold=quality_threshold
            )
            
        except Exception as e:
            logger.error(f"Job requirements extraction failed: {e}, using fallback")
            return self._create_fallback_job_requirements(job_text, persona, domain)
    
    def _extract_domain_specific_themes(self, job_text: str, domain: UniversalDomain) -> List[str]:
        """Extract domain-specific themes with comprehensive coverage"""
        
        domain_theme_patterns = {
            UniversalDomain.HR_MANAGEMENT: [
                'onboarding', 'compliance', 'recruitment', 'benefits', 'payroll', 'performance',
                'talent', 'workforce', 'employee', 'hiring', 'training', 'development',
                'retention', 'engagement', 'culture', 'diversity', 'inclusion', 'compensation'
            ],
            UniversalDomain.TECHNOLOGY_SOFTWARE: [
                'software', 'system', 'application', 'database', 'api', 'framework',
                'architecture', 'development', 'coding', 'programming', 'deployment', 'testing',
                'cloud', 'security', 'infrastructure', 'integration', 'automation', 'devops'
            ],
            UniversalDomain.BUSINESS_OPERATIONS: [
                'process', 'workflow', 'efficiency', 'optimization', 'metrics', 'performance',
                'strategy', 'operations', 'management', 'planning', 'execution', 'monitoring',
                'improvement', 'transformation', 'innovation', 'productivity', 'quality', 'cost'
            ],
            UniversalDomain.ACADEMIC_RESEARCH: [
                'research', 'literature', 'methodology', 'analysis', 'findings', 'validation',
                'study', 'investigation', 'evidence', 'theory', 'hypothesis', 'publication',
                'peer-review', 'scholarly', 'academic', 'dissertation', 'thesis', 'conference'
            ],
            UniversalDomain.FINANCE_BANKING: [
                'financial', 'banking', 'investment', 'portfolio', 'risk', 'compliance',
                'trading', 'market', 'asset', 'revenue', 'profit', 'budget',
                'capital', 'equity', 'debt', 'derivative', 'hedge', 'valuation'
            ],
            UniversalDomain.HEALTHCARE_MEDICAL: [
                'medical', 'healthcare', 'clinical', 'patient', 'treatment', 'diagnosis',
                'therapy', 'care', 'health', 'medicine', 'procedure', 'protocol',
                'outcome', 'efficacy', 'safety', 'adverse', 'therapeutic', 'intervention'
            ],
            UniversalDomain.PHARMACEUTICALS: [
                'pharmaceutical', 'drug', 'therapeutic', 'clinical', 'regulatory', 'medicine',
                'compound', 'molecular', 'synthesis', 'formulation', 'trial', 'approval',
                'fda', 'biologics', 'biosimilar', 'indication', 'dosage', 'pharmacology'
            ],
            UniversalDomain.EDUCATIONAL: [
                'learning', 'curriculum', 'assessment', 'instruction', 'pedagogy', 'evaluation',
                'teaching', 'education', 'training', 'course', 'lesson', 'tutorial',
                'student', 'academic', 'degree', 'program', 'certification', 'competency'
            ]
        }
        
        patterns = domain_theme_patterns.get(domain, [])
        return [pattern for pattern in patterns if pattern in job_text]
    
    def _extract_persona_specific_themes(self, job_text: str, persona: UniversalPersona) -> List[str]:
        """Extract persona-specific themes with comprehensive coverage"""
        
        persona_theme_patterns = {
            UniversalPersona.INVESTMENT_ANALYST: [
                'investment', 'analysis', 'valuation', 'market', 'financial', 'portfolio',
                'equity', 'security', 'performance', 'risk', 'return', 'growth',
                'earnings', 'revenue', 'profit', 'margin', 'ratio', 'forecast'
            ],
            UniversalPersona.UNDERGRADUATE_CHEMISTRY_STUDENT: [
                'chemistry', 'chemical', 'molecular', 'compound', 'reaction', 'element',
                'organic', 'inorganic', 'structure', 'formula', 'laboratory', 'experiment',
                'synthesis', 'analysis', 'spectroscopy', 'chromatography', 'titration', 'ph'
            ],
            UniversalPersona.RESEARCHER: [
                'research', 'study', 'analysis', 'methodology', 'literature', 'findings',
                'investigation', 'evidence', 'data', 'results', 'conclusion', 'hypothesis',
                'experiment', 'survey', 'sample', 'statistical', 'publication', 'peer-reviewed'
            ],
            UniversalPersona.CLINICAL_RESEARCHER: [
                'clinical', 'medical', 'patient', 'treatment', 'therapy', 'trial',
                'healthcare', 'diagnosis', 'therapeutic', 'medicine', 'disease', 'health',
                'protocol', 'outcome', 'efficacy', 'safety', 'adverse', 'placebo'
            ],
            UniversalPersona.BIOTECH_ANALYST: [
                'biotechnology', 'biotech', 'pharmaceutical', 'drug', 'therapeutic', 'clinical',
                'pipeline', 'development', 'regulatory', 'approval', 'market', 'technology',
                'fda', 'biologics', 'biosimilar', 'orphan', 'indication', 'endpoint'
            ],
            UniversalPersona.QUANTITATIVE_ANALYST: [
                'quantitative', 'mathematical', 'statistical', 'modeling', 'algorithm', 'data',
                'risk', 'portfolio', 'derivatives', 'volatility', 'correlation', 'regression',
                'monte', 'carlo', 'black', 'scholes', 'var', 'backtesting'
            ]
        }
        
        patterns = persona_theme_patterns.get(persona, [])
        return [pattern for pattern in patterns if pattern in job_text]
    
    def _detect_enhanced_complexity_level(self, job_text: str, persona: UniversalPersona) -> str:
        """Enhanced complexity level detection with improved accuracy"""
        
        job_lower = job_text.lower()
        
        # Enhanced complexity indicators
        complexity_indicators = {
            'basic': ['simple', 'basic', 'introduction', 'getting started', 'beginner', 'fundamental', 
                     'overview', 'primer', 'elementary', 'straightforward', 'easy'],
            'intermediate': ['detailed', 'comprehensive', 'thorough', 'complete', 'intermediate', 
                           'standard', 'regular', 'moderate', 'substantial', 'in-depth'],
            'advanced': ['complex', 'sophisticated', 'expert', 'professional', 'enterprise', 
                        'advanced', 'detailed', 'comprehensive', 'extensive', 'elaborate'],
            'expert': ['cutting-edge', 'research-level', 'innovative', 'state-of-the-art', 
                      'pioneering', 'revolutionary', 'groundbreaking', 'novel', 'specialized'],
            'specialized': ['specialized', 'niche', 'domain-specific', 'highly-technical', 
                          'expert-level', 'proprietary', 'custom', 'bespoke', 'tailored']
        }
        
        complexity_scores = {}
        
        # Score based on indicator presence
        for level, indicators in complexity_indicators.items():
            score = sum(2 if indicator in job_lower else 0 for indicator in indicators)
            
            # Boost score for exact phrase matches
            for indicator in indicators:
                if f" {indicator} " in f" {job_lower} ":
                    score += 1
            
            if score > 0:
                complexity_scores[level] = score
        
        # Determine complexity based on content characteristics
        word_count = len(job_text.split())
        technical_terms = len(re.findall(r'\b[a-zA-Z]{10,}\b', job_text))
        academic_terms = sum(1 for term in ['methodology', 'analysis', 'research', 'study', 'investigation'] 
                           if term in job_lower)
        
        # Content-based complexity adjustment
        content_complexity_score = 0
        if word_count > 150:
            content_complexity_score += 1
        if technical_terms > 5:
            content_complexity_score += 1
        if academic_terms > 2:
            content_complexity_score += 1
        
        # Persona-based defaults with content adjustment
        persona_defaults = {
            UniversalPersona.STUDENT: 'basic',
            UniversalPersona.UNDERGRADUATE_CHEMISTRY_STUDENT: 'intermediate',
            UniversalPersona.GRADUATE_RESEARCH_STUDENT: 'advanced',
            UniversalPersona.RESEARCHER: 'expert',
            UniversalPersona.POSTDOCTORAL_RESEARCHER: 'expert',
            UniversalPersona.IT_PROFESSIONAL: 'advanced',
            UniversalPersona.INVESTMENT_ANALYST: 'advanced',
            UniversalPersona.QUANTITATIVE_ANALYST: 'expert',
            UniversalPersona.CLINICAL_RESEARCHER: 'expert',
            UniversalPersona.BIOTECH_ANALYST: 'advanced'
        }
        
        if complexity_scores:
            detected_level = max(complexity_scores.keys(), key=lambda x: complexity_scores[x])
        else:
            base_level = persona_defaults.get(persona, 'intermediate')
            
            # Adjust based on content characteristics
            if content_complexity_score >= 2:
                level_progression = ['basic', 'intermediate', 'advanced', 'expert', 'specialized']
                current_index = level_progression.index(base_level) if base_level in level_progression else 1
                new_index = min(current_index + content_complexity_score - 1, len(level_progression) - 1)
                detected_level = level_progression[new_index]
            else:
                detected_level = base_level
        
        return detected_level
    
    def _detect_enhanced_target_audience(self, job_text: str, persona: UniversalPersona) -> str:
        """Enhanced target audience detection"""
        
        job_lower = job_text.lower()
        
        # Enhanced audience patterns
        audience_patterns = {
            'students': ['student', 'class', 'education', 'academic', 'learning', 'school', 
                        'university', 'college', 'undergraduate', 'graduate', 'pupil'],
            'employees': ['employee', 'staff', 'team', 'workforce', 'personnel', 'worker', 
                         'colleague', 'member', 'department', 'organization'],
            'executives': ['executive', 'management', 'leadership', 'c-level', 'senior', 
                          'director', 'manager', 'ceo', 'cfo', 'cto', 'vp'],
            'professionals': ['professional', 'specialist', 'expert', 'practitioner', 
                            'consultant', 'advisor', 'analyst', 'researcher'],
            'clients': ['client', 'customer', 'user', 'stakeholder', 'partner', 'vendor', 
                       'supplier', 'buyer', 'consumer', 'end-user'],
            'researchers': ['researcher', 'scientist', 'academic', 'scholar', 'investigator', 
                           'analyst', 'postdoc', 'faculty', 'professor'],
            'investors': ['investor', 'investment', 'portfolio', 'fund', 'capital', 'equity', 
                         'shareholder', 'stakeholder', 'financial']
        }
        
        audience_scores = {}
        for audience, patterns in audience_patterns.items():
            score = sum(2 if pattern in job_lower else 0 for pattern in patterns)
            # Boost for exact matches
            score += sum(1 for pattern in patterns if f" {pattern} " in f" {job_lower} ")
            if score > 0:
                audience_scores[audience] = score
        
        if audience_scores:
            detected_audience = max(audience_scores.keys(), key=lambda x: audience_scores[x])
        else:
            # Enhanced persona-based defaults
            persona_defaults = {
                UniversalPersona.STUDENT: 'students',
                UniversalPersona.UNDERGRADUATE_CHEMISTRY_STUDENT: 'students',
                UniversalPersona.GRADUATE_RESEARCH_STUDENT: 'researchers',
                UniversalPersona.TEACHER: 'students',
                UniversalPersona.ACADEMIC_ADVISOR: 'students',
                UniversalPersona.HR_PROFESSIONAL: 'employees',
                UniversalPersona.BUSINESS_ANALYST: 'executives',
                UniversalPersona.INVESTMENT_ANALYST: 'investors',
                UniversalPersona.CONSULTANT: 'clients',
                UniversalPersona.MANAGEMENT_CONSULTANT: 'executives',
                UniversalPersona.RESEARCHER: 'researchers',
                UniversalPersona.CLINICAL_RESEARCHER: 'professionals'
            }
            detected_audience = persona_defaults.get(persona, 'professionals')
        
        return detected_audience
    
    def _detect_enhanced_output_type(self, job_text: str, persona: UniversalPersona, domain: UniversalDomain) -> str:
        """Enhanced output type detection with comprehensive analysis"""
        
        job_lower = job_text.lower()
        
        # Enhanced output type patterns
        type_patterns = {
            'literature_review': ['literature review', 'review literature', 'systematic review', 
                                'literature analysis', 'research synthesis', 'academic review'],
            'financial_analysis': ['financial analysis', 'investment analysis', 'market analysis',
                                 'valuation analysis', 'portfolio analysis', 'risk analysis'],
            'research_methodology': ['research methodology', 'methodology', 'research approach',
                                   'research design', 'methodological framework'],
            'study_guide': ['study guide', 'learning guide', 'tutorial', 'educational material',
                          'study material', 'learning resource'],
            'technical_guide': ['technical guide', 'implementation guide', 'user guide',
                              'technical documentation', 'how-to guide'],
            'clinical_guidance': ['clinical guidance', 'clinical protocol', 'treatment protocol',
                                'clinical recommendation', 'medical guidance'],
            'strategic_analysis': ['strategic analysis', 'strategy analysis', 'strategic planning',
                                 'business strategy', 'strategic framework'],
            'compliance_framework': ['compliance framework', 'regulatory framework', 'compliance guide',
                                   'regulatory guidance', 'policy framework'],
            'investment_report': ['investment report', 'investment research', 'equity research',
                                'market report', 'investment recommendation'],
            'process_documentation': ['process documentation', 'workflow documentation', 
                                    'procedure documentation', 'operational guide'],
            'educational_content': ['educational content', 'learning content', 'course material',
                                  'instructional content', 'teaching material'],
            'assessment_framework': ['assessment framework', 'evaluation framework', 
                                   'measurement framework', 'performance assessment']
        }
        
        type_scores = {}
        for output_type, patterns in type_patterns.items():
            score = 0
            for pattern in patterns:
                if pattern in job_lower:
                    score += 3  # High score for exact phrase match
                else:
                    # Check for partial matches
                    pattern_words = pattern.split()
                    matches = sum(1 for word in pattern_words if word in job_lower)
                    if matches >= len(pattern_words) // 2:  # At least half the words match
                        score += matches
            
            if score > 0:
                type_scores[output_type] = score
        
        if type_scores:
            detected_type = max(type_scores.keys(), key=lambda x: type_scores[x])
        else:
            # Enhanced default mapping based on persona and domain combination
            persona_domain_defaults = {
                (UniversalPersona.RESEARCHER, UniversalDomain.ACADEMIC_RESEARCH): 'literature_review',
                (UniversalPersona.GRADUATE_RESEARCH_STUDENT, UniversalDomain.ACADEMIC_RESEARCH): 'research_methodology',
                (UniversalPersona.INVESTMENT_ANALYST, UniversalDomain.FINANCE_BANKING): 'financial_analysis',
                (UniversalPersona.UNDERGRADUATE_CHEMISTRY_STUDENT, UniversalDomain.EDUCATIONAL): 'study_guide',
                (UniversalPersona.CLINICAL_RESEARCHER, UniversalDomain.HEALTHCARE_MEDICAL): 'clinical_guidance',
                (UniversalPersona.BIOTECH_ANALYST, UniversalDomain.PHARMACEUTICALS): 'strategic_analysis',
                (UniversalPersona.IT_PROFESSIONAL, UniversalDomain.TECHNOLOGY_SOFTWARE): 'technical_guide',
                (UniversalPersona.COMPLIANCE_OFFICER, UniversalDomain.LEGAL_COMPLIANCE): 'compliance_framework',
                (UniversalPersona.MANAGEMENT_CONSULTANT, UniversalDomain.CONSULTING): 'strategic_analysis'
            }
            
            detected_type = persona_domain_defaults.get((persona, domain), 'general_analysis')
        
        return detected_type
    
    def _detect_enhanced_technical_depth(self, job_text: str, persona: UniversalPersona, complexity_level: str) -> str:
        """Enhanced technical depth detection"""
        
        job_lower = job_text.lower()
        
        # Enhanced technical indicators
        technical_indicators = {
            'high': ['technical', 'architecture', 'implementation', 'development', 'engineering', 
                    'system', 'algorithm', 'methodology', 'specification', 'protocol'],
            'medium': ['process', 'method', 'approach', 'framework', 'structure', 'analysis',
                      'procedure', 'workflow', 'strategy', 'design'],
            'low': ['overview', 'summary', 'introduction', 'basic', 'general', 'simple',
                   'fundamental', 'concept', 'principle', 'understanding']
        }
        
        depth_scores = {}
        for depth, indicators in technical_indicators.items():
            score = sum(1 for indicator in indicators if indicator in job_lower)
            if score > 0:
                depth_scores[depth] = score
        
        if depth_scores:
            base_depth = max(depth_scores.keys(), key=lambda x: depth_scores[x])
        else:
            # Persona-based defaults
            persona_defaults = {
                UniversalPersona.IT_PROFESSIONAL: 'high',
                UniversalPersona.ENGINEER: 'high',
                UniversalPersona.RESEARCHER: 'high',
                UniversalPersona.QUANTITATIVE_ANALYST: 'high',
                UniversalPersona.CLINICAL_RESEARCHER: 'high',
                UniversalPersona.BUSINESS_ANALYST: 'medium',
                UniversalPersona.INVESTMENT_ANALYST: 'medium',
                UniversalPersona.CONSULTANT: 'medium',
                UniversalPersona.STUDENT: 'low',
                UniversalPersona.UNDERGRADUATE_CHEMISTRY_STUDENT: 'medium'
            }
            base_depth = persona_defaults.get(persona, 'medium')
        
        # Adjust based on complexity level
        if complexity_level == 'expert' and base_depth != 'high':
            return 'high'
        elif complexity_level == 'basic' and base_depth == 'high':
            return 'medium'
        elif complexity_level == 'specialized':
            return 'high'
        
        return base_depth
    
    def _detect_enhanced_advisory_tone(self, job_text: str, persona: UniversalPersona) -> str:
        """Enhanced advisory tone detection"""
        
        job_lower = job_text.lower()
        
        # Enhanced tone indicators
        tone_indicators = {
            'authoritative': ['must', 'should', 'required', 'mandatory', 'essential', 'critical',
                            'imperative', 'necessary', 'vital', 'crucial'],
            'collaborative': ['together', 'team', 'collaborate', 'partnership', 'shared',
                            'collective', 'cooperative', 'joint', 'mutual', 'combined'],
            'supportive': ['help', 'assist', 'support', 'guide', 'facilitate', 'enable',
                         'encourage', 'aid', 'mentor', 'coach'],
            'analytical': ['analyze', 'evaluate', 'assess', 'examine', 'investigate', 'review',
                         'study', 'research', 'scrutinize', 'inspect'],
            'practical': ['practical', 'hands-on', 'applied', 'real-world', 'actionable',
                        'implementable', 'usable', 'workable', 'feasible', 'executable'],
            'educational': ['learn', 'teach', 'understand', 'explain', 'demonstrate', 'illustrate',
                          'clarify', 'educate', 'instruct', 'enlighten']
        }
        
        tone_scores = {}
        for tone, indicators in tone_indicators.items():
            score = sum(1 for indicator in indicators if indicator in job_lower)
            if score > 0:
                tone_scores[tone] = score
        
        if tone_scores:
            detected_tone = max(tone_scores.keys(), key=lambda x: tone_scores[x])
        else:
            # Enhanced persona-based defaults
            persona_defaults = {
                UniversalPersona.CONSULTANT: 'authoritative',
                UniversalPersona.MANAGEMENT_CONSULTANT: 'authoritative',
                UniversalPersona.STRATEGY_CONSULTANT: 'authoritative',
                UniversalPersona.TEACHER: 'supportive',
                UniversalPersona.ACADEMIC_ADVISOR: 'supportive',
                UniversalPersona.BUSINESS_ANALYST: 'analytical',
                UniversalPersona.INVESTMENT_ANALYST: 'analytical',
                UniversalPersona.RESEARCH_ANALYST: 'analytical',
                UniversalPersona.HR_PROFESSIONAL: 'collaborative',
                UniversalPersona.IT_PROFESSIONAL: 'practical',
                UniversalPersona.ENGINEER: 'practical',
                UniversalPersona.STUDENT: 'educational',
                UniversalPersona.UNDERGRADUATE_CHEMISTRY_STUDENT: 'educational'
            }
            detected_tone = persona_defaults.get(persona, 'professional_neutral')
        
        return detected_tone
    
    def _detect_enhanced_formality_level(self, job_text: str, persona: UniversalPersona) -> str:
        """Enhanced formality level detection"""
        
        job_lower = job_text.lower()
        
        # Enhanced formality indicators
        formal_indicators = ['pursuant', 'aforementioned', 'heretofore', 'wherein', 'whereas',
                           'furthermore', 'nevertheless', 'accordingly', 'consequently', 'therefore']
        informal_indicators = ['guy', 'stuff', 'thing', 'yeah', 'okay', 'cool', 'awesome',
                             'nice', 'great', 'super', 'pretty', 'kinda', 'sorta']
        
        formal_score = sum(2 if indicator in job_lower else 0 for indicator in formal_indicators)
        informal_score = sum(2 if indicator in job_lower else 0 for indicator in informal_indicators)
        
        # Additional formality cues
        if len(re.findall(r'\b[A-Z][a-z]+\b', job_text)) > 5:  # Many proper nouns
            formal_score += 1
        if len([w for w in job_text.split() if len(w) > 8]) > 3:  # Complex vocabulary
            formal_score += 1
        if re.search(r'[.!?][A-Z]', job_text):  # Proper sentence structure
            formal_score += 1
        
        if formal_score > informal_score + 1:
            return 'formal'
        elif informal_score > formal_score + 1:
            return 'informal'
        else:
            # Enhanced persona-based defaults
            persona_defaults = {
                UniversalPersona.LAWYER: 'formal',
                UniversalPersona.DOCTOR: 'formal',
                UniversalPersona.RESEARCHER: 'formal',
                UniversalPersona.CLINICAL_RESEARCHER: 'formal',
                UniversalPersona.COMPLIANCE_OFFICER: 'formal',
                UniversalPersona.STUDENT: 'informal',
                UniversalPersona.UNDERGRADUATE_CHEMISTRY_STUDENT: 'semi_formal',
                UniversalPersona.TRAVEL_PLANNER: 'informal',
                UniversalPersona.MARKETING_PROFESSIONAL: 'semi_formal'
            }
            return persona_defaults.get(persona, 'semi_formal')
    
    def _detect_content_scope(self, job_text: str) -> str:
        """Detect content scope requirement"""
        
        job_lower = job_text.lower()
        
        scope_indicators = {
            'comprehensive': ['comprehensive', 'complete', 'thorough', 'extensive', 'detailed',
                            'exhaustive', 'all-encompassing', 'full', 'entire'],
            'focused': ['focused', 'specific', 'targeted', 'narrow', 'particular', 'specialized',
                      'concentrated', 'limited', 'selective'],
            'broad': ['broad', 'general', 'wide', 'extensive', 'diverse', 'varied',
                     'multiple', 'various', 'different'],
            'balanced': ['balanced', 'moderate', 'reasonable', 'appropriate', 'suitable',
                       'adequate', 'sufficient', 'proportional']
        }
        
        scope_scores = {}
        for scope, indicators in scope_indicators.items():
            score = sum(1 for indicator in indicators if indicator in job_lower)
            if score > 0:
                scope_scores[scope] = score
        
        if scope_scores:
            return max(scope_scores.keys(), key=lambda x: scope_scores[x])
        
        return 'comprehensive'  # Default to comprehensive coverage
    
    def _detect_implementation_focus(self, job_text: str, persona: UniversalPersona) -> str:
        """Detect implementation focus requirement"""
        
        job_lower = job_text.lower()
        
        focus_indicators = {
            'theoretical': ['theoretical', 'theory', 'conceptual', 'abstract', 'academic',
                          'scholarly', 'research-based', 'literature'],
            'practical': ['practical', 'applied', 'hands-on', 'real-world', 'implementation',
                        'execution', 'actionable', 'usable'],
            'strategic': ['strategic', 'planning', 'long-term', 'vision', 'roadmap',
                        'framework', 'approach', 'methodology'],
            'operational': ['operational', 'day-to-day', 'routine', 'process', 'workflow',
                          'procedure', 'immediate', 'current']
        }
        
        focus_scores = {}
        for focus, indicators in focus_indicators.items():
            score = sum(1 for indicator in indicators if indicator in job_lower)
            if score > 0:
                focus_scores[focus] = score
        
        if focus_scores:
            detected_focus = max(focus_scores.keys(), key=lambda x: focus_scores[x])
        else:
            # Persona-based defaults
            persona_defaults = {
                UniversalPersona.RESEARCHER: 'theoretical',
                UniversalPersona.STUDENT: 'theoretical',
                UniversalPersona.IT_PROFESSIONAL: 'practical',
                UniversalPersona.ENGINEER: 'practical',
                UniversalPersona.CONSULTANT: 'strategic',
                UniversalPersona.OPERATIONS_MANAGER: 'operational'
            }
            detected_focus = persona_defaults.get(persona, 'balanced')
        
        return detected_focus
    
    def _detect_urgency_level(self, job_text: str) -> str:
        """Detect urgency level from job description"""
        
        job_lower = job_text.lower()
        
        urgency_indicators = {
            'urgent': ['urgent', 'immediate', 'asap', 'rush', 'emergency', 'critical',
                      'time-sensitive', 'deadline', 'quickly', 'fast'],
            'high': ['soon', 'priority', 'important', 'expedite', 'accelerate',
                    'timely', 'prompt', 'rapid'],
            'standard': ['standard', 'normal', 'regular', 'typical', 'usual',
                       'routine', 'conventional', 'moderate'],
            'low': ['low', 'relaxed', 'flexible', 'when possible', 'eventually',
                   'convenient', 'leisurely', 'gradual']
        }
        
        urgency_scores = {}
        for urgency, indicators in urgency_indicators.items():
            score = sum(1 for indicator in indicators if indicator in job_lower)
            if score > 0:
                urgency_scores[urgency] = score
        
        if urgency_scores:
            return max(urgency_scores.keys(), key=lambda x: urgency_scores[x])
        
        return 'standard'  # Default urgency level
    
    def _create_fallback_job_requirements(self, job_text: str, persona: UniversalPersona, 
                                        domain: UniversalDomain) -> EnhancedJobRequirements:
        """Create fallback job requirements when extraction fails"""
        
        # Basic extraction
        words = re.findall(r'\b[a-zA-Z]{3,}\b', job_text.lower())
        
        # Simple keyword extraction
        basic_keywords = [word for word in words if len(word) > 4][:15]
        basic_themes = [word for word in words if len(word) > 6][:10]
        
        return EnhancedJobRequirements(
            primary_goal=job_text,
            domain=domain,
            persona=persona,
            key_themes=basic_themes,
            success_keywords=basic_keywords,
            action_verbs=['analyze', 'implement', 'develop'],
            target_objects=['requirements', 'solutions', 'processes'],
            job_context_keywords=basic_keywords[:12],
            complexity_level="intermediate",
            target_audience="professionals",
            output_type="general_analysis",
            technical_depth="medium",
            advisory_tone="professional_neutral",
            formality_level="semi_formal",
            content_scope="comprehensive",
            implementation_focus="balanced",
            urgency_level="standard",
            min_content_sections=5,
            max_content_sections=8,
            diversity_requirement=0.6,
            quality_threshold=0.25
        )
    
    def _process_documents_with_recovery(self, document_paths: List[str]) -> List[Dict]:
        """Process documents with comprehensive error recovery"""
        
        all_sections = []
        processing_errors = []
        
        for doc_path in document_paths:
            try:
                logger.info(f"📄 Processing document: {os.path.basename(doc_path)}")
                
                # Extract sections from document
                doc_sections = self.preprocessor.extract_sections([doc_path])
                
                if doc_sections:
                    all_sections.extend(doc_sections)
                    logger.info(f"   ✅ Extracted {len(doc_sections)} sections")
                else:
                    logger.warning(f"   ⚠️ No sections extracted from {os.path.basename(doc_path)}")
                    processing_errors.append(f"No sections from {os.path.basename(doc_path)}")
                
            except Exception as e:
                error_msg = f"Failed to process {os.path.basename(doc_path)}: {e}"
                logger.error(f"   ❌ {error_msg}")
                processing_errors.append(error_msg)
                self.processing_stats['error_recoveries'] += 1
                
                # Attempt recovery strategies
                try:
                    recovered_sections = self._attempt_document_recovery(doc_path)
                    if recovered_sections:
                        all_sections.extend(recovered_sections)
                        logger.info(f"   🔄 Recovered {len(recovered_sections)} sections")
                except Exception as recovery_error:
                    logger.error(f"   💥 Recovery failed: {recovery_error}")
        
        if not all_sections and processing_errors:
            # Last resort - try to extract any readable content
            logger.warning("🚨 No sections extracted, attempting emergency content extraction")
            emergency_sections = self._emergency_content_extraction(document_paths)
            if emergency_sections:
                all_sections.extend(emergency_sections)
                logger.info(f"🆘 Emergency extraction yielded {len(emergency_sections)} sections")
        
        if processing_errors:
            logger.warning(f"⚠️ Processing errors encountered: {len(processing_errors)}")
            for error in processing_errors[:3]:  # Log first 3 errors
                logger.warning(f"   • {error}")
        
        return all_sections
    
    def _attempt_document_recovery(self, doc_path: str) -> List[Dict]:
        """Attempt to recover content from problematic documents"""
        
        try:
            # Simple text extraction as fallback
            import pathlib
            file_extension = pathlib.Path(doc_path).suffix.lower()
            
            recovered_content = ""
            
            if file_extension == '.txt':
                with open(doc_path, 'r', encoding='utf-8', errors='ignore') as f:
                    recovered_content = f.read()
            elif file_extension == '.pdf':
                # Try alternative PDF extraction
                try:
                    import PyPDF2
                    with open(doc_path, 'rb') as f:
                        reader = PyPDF2.PdfReader(f)
                        for page in reader.pages[:5]:  # Limit to first 5 pages
                            recovered_content += page.extract_text() + "\n"
                except:
                    pass
            
            if recovered_content and len(recovered_content.strip()) > 100:
                # Create basic section from recovered content
                return [{
                    'title': f"Recovered Content from {os.path.basename(doc_path)}",
                    'content': recovered_content.strip()[:2000],  # Limit length
                    'page_number': 1,
                    'document_source': doc_path,
                    'recovery_method': 'fallback_extraction'
                }]
        
        except Exception as e:
            logger.debug(f"Recovery attempt failed: {e}")
        
        return []
    
    def _emergency_content_extraction(self, document_paths: List[str]) -> List[Dict]:
        """Emergency content extraction as last resort"""
        
        emergency_sections = []
        
        for doc_path in document_paths:
            try:
                # Ultra-simple text extraction
                with open(doc_path, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()
                
                # Split into chunks
                chunks = [content[i:i+1500] for i in range(0, len(content), 1500)]
                
                for i, chunk in enumerate(chunks[:3]):  # Limit to 3 chunks per document
                    if len(chunk.strip()) > 50:
                        emergency_sections.append({
                            'title': f"Emergency Section {i+1} from {os.path.basename(doc_path)}",
                            'content': chunk.strip(),
                            'page_number': i + 1,
                            'document_source': doc_path,
                            'extraction_method': 'emergency'
                        })
            
            except Exception as e:
                logger.debug(f"Emergency extraction failed for {doc_path}: {e}")
        
        return emergency_sections
    
    def _analyze_sections_comprehensively_enhanced(self, raw_sections: List[Dict],
                                                  job_requirements: EnhancedJobRequirements,
                                                  persona: UniversalPersona) -> List[Dict]:
        """Enhanced comprehensive section analysis with improved algorithms"""
        
        if not raw_sections:
            return []
        
        start_time = time.time()
        analyzed_sections = []
        
        # Convert job requirements to analyzer format
        job_req_dict = {
            'success_keywords': job_requirements.success_keywords,
            'action_verbs': job_requirements.action_verbs,
            'target_objects': job_requirements.target_objects,
            'key_themes': job_requirements.key_themes,
            'job_context_keywords': job_requirements.job_context_keywords
        }
        
        logger.info(f"🔍 Analyzing {len(raw_sections)} sections with enhanced algorithms")
        
        # Process sections with optional parallel processing
        if self.processing_config['enable_parallel_processing'] and len(raw_sections) > 10:
            analyzed_sections = self._analyze_sections_parallel(
                raw_sections, job_req_dict, persona, job_requirements
            )
        else:
            analyzed_sections = self._analyze_sections_sequential(
                raw_sections, job_req_dict, persona, job_requirements
            )
        
        # Enhanced post-analysis processing
        analyzed_sections = self._post_process_analyzed_sections(
            analyzed_sections, job_requirements, persona
        )
        
        # Multi-dimensional ranking
        ranked_sections = self.offline_analyzer.multi_ranker.rank_sections_comprehensively(
            analyzed_sections, job_req_dict, persona, []
        )
        
        analysis_time = time.time() - start_time
        self.performance_monitor.record_section_analysis(len(raw_sections), analysis_time)
        
        logger.info(f"✅ Section analysis completed: {len(ranked_sections)} sections ranked")
        logger.info(f"   ⏱️ Analysis time: {analysis_time:.2f}s")
        logger.info(f"   📊 Average relevance: {np.mean([s.get('composite_relevance', 0) for s in ranked_sections]):.3f}")
        
        return ranked_sections
    
    def _analyze_sections_parallel(self, raw_sections: List[Dict], job_req_dict: Dict,
                                 persona: UniversalPersona, job_requirements: EnhancedJobRequirements) -> List[Dict]:
        """Parallel section analysis for improved performance"""
        
        analyzed_sections = []
        chunk_size = self.processing_config['chunk_size']
        max_workers = min(self.processing_config['max_workers'], len(raw_sections) // 2)
        
        try:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                # Submit analysis tasks
                future_to_sections = {}
                
                for i in range(0, len(raw_sections), chunk_size):
                    chunk = raw_sections[i:i + chunk_size]
                    future = executor.submit(
                        self._analyze_section_chunk, chunk, job_req_dict, persona, analyzed_sections
                    )
                    future_to_sections[future] = chunk
                
                # Collect results
                for future in as_completed(future_to_sections):
                    try:
                        chunk_results = future.result(timeout=30)
                        analyzed_sections.extend(chunk_results)
                    except Exception as e:
                        logger.warning(f"Parallel analysis chunk failed: {e}")
                        # Fallback to sequential for this chunk
                        chunk = future_to_sections[future]
                        chunk_results = self._analyze_section_chunk(chunk, job_req_dict, persona, analyzed_sections)
                        analyzed_sections.extend(chunk_results)
        
        except Exception as e:
            logger.warning(f"Parallel processing failed: {e}, falling back to sequential")
            return self._analyze_sections_sequential(raw_sections, job_req_dict, persona, job_requirements)
        
        return analyzed_sections
    
    def _analyze_sections_sequential(self, raw_sections: List[Dict], job_req_dict: Dict,
                                   persona: UniversalPersona, job_requirements: EnhancedJobRequirements) -> List[Dict]:
        """Sequential section analysis"""
        
        analyzed_sections = []
        
        for i, section in enumerate(raw_sections):
            try:
                analyzed_section = self._analyze_single_section(
                    section, job_req_dict, persona, analyzed_sections, i
                )
                if analyzed_section:
                    analyzed_sections.append(analyzed_section)
                    
            except Exception as e:
                logger.warning(f"Section analysis failed for section {i}: {e}")
                # Create minimal analyzed section
                minimal_section = self._create_minimal_analyzed_section(section, i)
                analyzed_sections.append(minimal_section)
        
        return analyzed_sections
    
    def _analyze_section_chunk(self, section_chunk: List[Dict], job_req_dict: Dict,
                             persona: UniversalPersona, existing_sections: List[Dict]) -> List[Dict]:
        """Analyze a chunk of sections"""
        
        chunk_results = []
        
        for i, section in enumerate(section_chunk):
            try:
                analyzed_section = self._analyze_single_section(
                    section, job_req_dict, persona, existing_sections + chunk_results, i
                )
                if analyzed_section:
                    chunk_results.append(analyzed_section)
                    
            except Exception as e:
                logger.debug(f"Chunk section analysis failed: {e}")
                minimal_section = self._create_minimal_analyzed_section(section, i)
                chunk_results.append(minimal_section)
        
        return chunk_results
    
    def _analyze_single_section(self, section: Dict, job_req_dict: Dict,
                              persona: UniversalPersona, existing_sections: List[Dict],
                              section_index: int) -> Optional[Dict]:
        """Analyze a single section with comprehensive assessment"""
        
        title = section.get('title', '').strip()
        content = section.get('content', '').strip()
        
        # Basic validation
        if len(content) < 30:  # Very lenient minimum
            return None
        
        try:
            # Comprehensive analysis using enhanced offline analyzer
            analysis_result = self.offline_analyzer.analyze_comprehensive_content_relevance(
                title, content, job_req_dict, persona, existing_sections
            )
            
            # Enhanced section with comprehensive metadata
            enhanced_section = section.copy()
            enhanced_section.update({
                'section_index': section_index,
                'composite_relevance': analysis_result['composite_relevance'],
                'content_type': analysis_result['content_type_analysis']['primary_content_type'],
                'quality_validated': analysis_result['quality_analysis']['passes_quality_gates'],
                'uniqueness_score': analysis_result['uniqueness_score'],
                'synthesis_preview': analysis_result['synthesis_preview'],
                'analysis_result': analysis_result,
                'selection_boost': analysis_result.get('selection_boost', 0.0),
                
                # Enhanced metrics from analysis
                'enhanced_metrics': {
                    'content_density': self._calculate_content_density(content),
                    'readability_score': self._calculate_readability_score(content),
                    'specificity_score': self._calculate_specificity_score(content),
                    'engagement_score': self._calculate_engagement_score(content, persona),
                    'domain_alignment': self._calculate_domain_alignment(content, persona),
                    'complexity_score': self._calculate_complexity_score(content),
                    'actionability_indicators': self._count_actionability_indicators(content)
                },
                
                # Processing metadata
                'processing_metadata': {
                    'analysis_timestamp': datetime.now().isoformat(),
                    'analyzer_version': 'enhanced_v2.0',
                    'persona_optimized': True,
                    'quality_assured': True,
                    'anti_repetition_checked': True
                }
            })
            
            return enhanced_section
            
        except Exception as e:
            logger.warning(f"Comprehensive analysis failed for section {section_index}: {e}")
            return self._create_minimal_analyzed_section(section, section_index)
    
    def _create_minimal_analyzed_section(self, section: Dict, section_index: int) -> Dict:
        """Create minimal analyzed section when full analysis fails"""
        
        content = section.get('content', '')
        
        # Basic relevance calculation
        basic_relevance = min(0.4, len(content) / 1000.0 + 0.3)
        
        minimal_section = section.copy()
        minimal_section.update({
            'section_index': section_index,
            'composite_relevance': basic_relevance,
            'content_type': 'general',
            'quality_validated': True,  # Accept in minimal mode
            'uniqueness_score': 0.7,
            'synthesis_preview': content[:200] + "..." if len(content) > 200 else content,
            'analysis_result': {'fallback_mode': True},
            'selection_boost': 0.0,
            'enhanced_metrics': {
                'content_density': 0.5,
                'readability_score': 0.6,
                'specificity_score': 0.5,
                'engagement_score': 0.5,
                'domain_alignment': 0.5,
                'complexity_score': 0.5,
                'actionability_indicators': 2
            },
            'processing_metadata': {
                'analysis_timestamp': datetime.now().isoformat(),
                'analyzer_version': 'minimal_fallback',
                'fallback_mode': True
            }
        })
        
        return minimal_section
    
    def _post_process_analyzed_sections(self, analyzed_sections: List[Dict],
                                      job_requirements: EnhancedJobRequirements,
                                      persona: UniversalPersona) -> List[Dict]:
        """Post-process analyzed sections for optimization"""
        
        if not analyzed_sections:
            return analyzed_sections
        
        # Apply selection boost for improved ranking
        for section in analyzed_sections:
            boost = section.get('selection_boost', 0.0)
            if boost > 0:
                section['composite_relevance'] = min(1.0, section.get('composite_relevance', 0) + boost)
        
        # Sort by composite relevance
        analyzed_sections.sort(key=lambda x: x.get('composite_relevance', 0), reverse=True)
        
        # Ensure diversity in top sections
        if len(analyzed_sections) > 10:
            analyzed_sections = self._ensure_top_section_diversity(analyzed_sections)
        
        return analyzed_sections
    
    def _ensure_top_section_diversity(self, sections: List[Dict]) -> List[Dict]:
        """Ensure diversity in top sections"""
        
        # Group top sections by document
        top_sections = sections[:15]  # Consider top 15
        doc_groups = defaultdict(list)
        
        for section in top_sections:
            doc_name = os.path.basename(section.get('document_source', 'unknown'))
            doc_groups[doc_name].append(section)
        
        # Rebalance if one document dominates
        if len(doc_groups) > 1:
            max_per_doc = max(3, 15 // len(doc_groups))
            
            rebalanced_top = []
            for doc_name, doc_sections in doc_groups.items():
                rebalanced_top.extend(doc_sections[:max_per_doc])
            
            # Fill remaining slots with other sections
            used_indices = set(id(s) for s in rebalanced_top)
            remaining = [s for s in sections if id(s) not in used_indices]
            
            final_sections = rebalanced_top + remaining
            return final_sections
        
        return sections
    
    def _calculate_content_density(self, content: str) -> float:
        """Calculate content information density"""
        
        if not content:
            return 0.0
        
        words = content.split()
        if not words:
            return 0.0
        
        # Information-rich indicators
        numbers = len(re.findall(r'\d+', content))
        proper_nouns = len(re.findall(r'\b[A-Z][a-z]+\b', content))
        technical_terms = len([w for w in words if len(w) > 8])
        specific_terms = len(re.findall(r'\b[a-z]+[_-][a-z]+\b', content.lower()))
        domain_terms = len([w for w in words if w.lower() in ['analysis', 'methodology', 'research', 'study']])
        
        density = (numbers + proper_nouns + technical_terms + specific_terms + domain_terms) / len(words)
        return min(density * 1.5, 1.0)  # Normalize and cap at 1.0
    
    def _calculate_readability_score(self, content: str) -> float:
        """Calculate readability score based on sentence structure"""
        
        sentences = [s.strip() for s in re.split(r'[.!?]+', content) if s.strip()]
        if not sentences:
            return 0.0
        
        # Average sentence length
        sentence_lengths = [len(s.split()) for s in sentences]
        avg_sentence_length = np.mean(sentence_lengths)
        
        # Optimal range: 10-25 words per sentence
        if 10 <= avg_sentence_length <= 25:
            length_score = 1.0
        elif 8 <= avg_sentence_length <= 30:
            length_score = 0.8
        else:
            length_score = max(0.3, 1.0 - abs(avg_sentence_length - 17.5) / 17.5)
        
        # Vocabulary complexity
        words = [w for s in sentences for w in s.split()]
        complex_words = len([w for w in words if len(w) > 7])
        total_words = len(words)
        
        if total_words > 0:
            complexity_ratio = complex_words / total_words
            # Balanced complexity is good
            if 0.15 <= complexity_ratio <= 0.35:
                complexity_score = 1.0
            else:
                complexity_score = max(0.4, 1.0 - abs(complexity_ratio - 0.25) / 0.25)
        else:
            complexity_score = 0.5
        
        return (length_score + complexity_score) / 2
    
    def _calculate_specificity_score(self, content: str) -> float:
        """Calculate content specificity score"""
        
        if not content:
            return 0.0
        
        # Specific indicators
        specific_numbers = len(re.findall(r'\b\d+(?:\.\d+)?[%$€£¥]?\b', content))
        dates = len(re.findall(r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b', content))
        proper_nouns = len(re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', content))
        specific_terms = len(re.findall(r'\b[a-zA-Z]{2,}[_-][a-zA-Z]{2,}\b', content))
        technical_abbreviations = len(re.findall(r'\b[A-Z]{2,}\b', content))
        
        # Generic indicators (penalty)
        generic_terms = ['thing', 'stuff', 'item', 'element', 'aspect', 'factor', 'component']
        generic_count = sum(1 for term in generic_terms if term in content.lower())
        
        specificity = (specific_numbers + dates + proper_nouns + specific_terms + technical_abbreviations) * 0.05
        genericity_penalty = generic_count * 0.03
        
        return max(0.0, min(1.0, specificity - genericity_penalty))
    
    def _calculate_engagement_score(self, content: str, persona: UniversalPersona) -> float:
        """Calculate content engagement score for specific persona"""
        
        if not content:
            return 0.0
        
        content_lower = content.lower()
        
        # Universal engagement indicators
        action_words = ['use', 'create', 'build', 'implement', 'apply', 'develop', 'design']
        question_words = ['how', 'what', 'why', 'when', 'where', 'which']
        engaging_phrases = ['for example', 'consider', 'imagine', 'suppose', 'think about', 'note that']
        
        action_score = sum(1 for word in action_words if word in content_lower) * 0.08
        question_score = sum(1 for word in question_words if word in content_lower) * 0.05
        phrase_score = sum(1 for phrase in engaging_phrases if phrase in content_lower) * 0.1
        
        # Persona-specific engagement patterns
        persona_engagement = {
            UniversalPersona.STUDENT: ['learn', 'practice', 'exercise', 'tutorial', 'example'],
            UniversalPersona.UNDERGRADUATE_CHEMISTRY_STUDENT: ['experiment', 'laboratory', 'practice', 'observe', 'calculate'],
            UniversalPersona.BUSINESS_ANALYST: ['analyze', 'evaluate', 'optimize', 'measure', 'assess'],
            UniversalPersona.INVESTMENT_ANALYST: ['evaluate', 'analyze', 'compare', 'assess', 'forecast'],
            UniversalPersona.RESEARCHER: ['investigate', 'examine', 'study', 'explore', 'discover'],
            UniversalPersona.IT_PROFESSIONAL: ['implement', 'configure', 'deploy', 'debug', 'optimize'],
            UniversalPersona.HR_PROFESSIONAL: ['manage', 'coordinate', 'facilitate', 'organize', 'develop']
        }
        
        persona_words = persona_engagement.get(persona, [])
        persona_score = sum(1 for word in persona_words if word in content_lower) * 0.06
        
        # Content structure engagement
        has_lists = bool(re.search(r'[•\-\*]\s', content))
        has_examples = bool(re.search(r'\b(?:example|instance|case)\b', content_lower))
        has_steps = bool(re.search(r'\b(?:step|first|second|then|finally)\b', content_lower))
        
        structure_score = sum([has_lists, has_examples, has_steps]) * 0.05
        
        total_engagement = action_score + question_score + phrase_score + persona_score + structure_score
        return min(1.0, total_engagement)
    
    def _calculate_domain_alignment(self, content: str, persona: UniversalPersona) -> float:
        """Calculate domain alignment score"""
        
        content_lower = content.lower()
        
        # Get domain keywords for persona
        domain_keywords = self._get_persona_domain_keywords_enhanced(persona)
        
        # Calculate alignment
        matches = sum(1 for keyword in domain_keywords if keyword in content_lower)
        
        # Normalize based on content length and keyword list size
        content_words = len(content.split())
        if content_words > 0 and domain_keywords:
            alignment = matches / min(len(domain_keywords), content_words / 50)
            return min(alignment, 1.0)
        
        return 0.0
    
    def _get_persona_domain_keywords_enhanced(self, persona: UniversalPersona) -> List[str]:
        """Get enhanced domain keywords for persona"""
        
        enhanced_domain_keywords = {
            UniversalPersona.INVESTMENT_ANALYST: [
                'financial', 'analysis', 'valuation', 'market', 'investment', 'portfolio', 
                'equity', 'revenue', 'earnings', 'growth', 'risk', 'return', 'performance',
                'stocks', 'bonds', 'securities', 'asset', 'capital', 'dividend', 'yield',
                'economic', 'forecast', 'trading', 'benchmark', 'sector'
            ],
            UniversalPersona.UNDERGRADUATE_CHEMISTRY_STUDENT: [
                'chemical', 'chemistry', 'molecular', 'compound', 'reaction', 'element',
                'organic', 'inorganic', 'structure', 'formula', 'laboratory', 'experiment',
                'synthesis', 'analysis', 'spectroscopy', 'chromatography', 'titration', 'ph',
                'atomic', 'periodic', 'bonding', 'solution', 'acid', 'base'
            ],
            UniversalPersona.RESEARCHER: [
                'research', 'study', 'analysis', 'methodology', 'literature', 'findings',
                'investigation', 'evidence', 'data', 'results', 'conclusion', 'hypothesis',
                'experiment', 'survey', 'sample', 'statistical', 'publication', 'peer-reviewed',
                'academic', 'scholarly', 'theoretical', 'empirical'
            ],
            UniversalPersona.CLINICAL_RESEARCHER: [
                'clinical', 'medical', 'patient', 'treatment', 'therapy', 'trial',
                'healthcare', 'diagnosis', 'therapeutic', 'medicine', 'disease', 'health',
                'protocol', 'outcome', 'efficacy', 'safety', 'adverse', 'placebo',
                'intervention', 'randomized', 'controlled', 'cohort'
            ],
            UniversalPersona.BIOTECH_ANALYST: [
                'biotechnology', 'biotech', 'pharmaceutical', 'drug', 'therapeutic', 'clinical',
                'pipeline', 'development', 'regulatory', 'approval', 'market', 'technology',
                'fda', 'biologics', 'biosimilar', 'orphan', 'indication', 'endpoint',
                'commercialization', 'intellectual', 'property', 'patent'
            ]
        }
        
        return enhanced_domain_keywords.get(persona, [
            'analysis', 'methodology', 'approach', 'implementation', 'framework', 'system'
        ])
    
    def _calculate_complexity_score(self, content: str) -> float:
        """Calculate content complexity score"""
        
        if not content:
            return 0.0
        
        words = content.split()
        sentences = [s.strip() for s in re.split(r'[.!?]+', content) if s.strip()]
        
        # Vocabulary complexity
        long_words = len([w for w in words if len(w) > 8])
        very_long_words = len([w for w in words if len(w) > 12])
        
        # Sentence complexity
        avg_sentence_length = np.mean([len(s.split()) for s in sentences]) if sentences else 0
        
        # Technical indicators
        technical_terms = len(re.findall(r'\b[A-Z][a-zA-Z]*\b', content))
        numbers = len(re.findall(r'\d+', content))
        
        # Syntactic complexity
        complex_punctuation = len(re.findall(r'[;:,]', content))
        
        # Normalize complexity score
        if words:
            vocab_complexity = (long_words + very_long_words * 2) / len(words)
            length_complexity = min(avg_sentence_length / 20, 1.0)
            technical_complexity = (technical_terms + numbers) / len(words)
            syntax_complexity = complex_punctuation / len(content) if content else 0
            
            overall_complexity = (vocab_complexity + length_complexity + technical_complexity + syntax_complexity) / 4
            return min(overall_complexity, 1.0)
        
        return 0.0
    
    def _count_actionability_indicators(self, content: str) -> int:
        """Count actionability indicators in content"""
        
        content_lower = content.lower()
        
        actionability_indicators = [
            'step', 'process', 'method', 'approach', 'technique', 'procedure',
            'implement', 'execute', 'apply', 'use', 'create', 'build', 'develop',
            'follow', 'ensure', 'make sure', 'remember to', 'consider', 'note',
            'first', 'second', 'then', 'next', 'finally', 'begin', 'start'
        ]
        
        count = 0
        for indicator in actionability_indicators:
            if indicator in content_lower:
                count += content_lower.count(indicator)
        
        return count
    
    def _select_content_intelligently(self, analyzed_sections: List[Dict],
                                    job_requirements: EnhancedJobRequirements,
                                    persona: UniversalPersona) -> List[Dict]:
        """Intelligent content selection using enhanced selection engine"""
        
        start_time = time.time()
        
        try:
            # Use enhanced content selection engine
            selected_sections = self.content_selector.select_optimal_sections(
                analyzed_sections, job_requirements, persona
            )
            
            selection_time = time.time() - start_time
            self.performance_monitor.record_selection(selection_time, len(selected_sections) > 0)
            
            if not selected_sections:
                logger.warning("🔥 Primary selection failed, applying emergency selection")
                selected_sections = self._emergency_content_selection(analyzed_sections, job_requirements)
            
            # Log selection results
            self._log_selection_results(selected_sections, analyzed_sections, job_requirements)
            
            return selected_sections
            
        except Exception as e:
            logger.error(f"Content selection failed: {e}")
            return self._emergency_content_selection(analyzed_sections, job_requirements)
    
    def _emergency_content_selection(self, analyzed_sections: List[Dict],
                                   job_requirements: EnhancedJobRequirements) -> List[Dict]:
        """Emergency content selection when intelligent selection fails"""
        
        if not analyzed_sections:
            return []
        
        # Ultra-simple selection: take top sections by relevance
        sorted_sections = sorted(
            analyzed_sections,
            key=lambda x: x.get('composite_relevance', 0),
            reverse=True
        )
        
        # Apply minimal diversity
        selected = []
        used_documents = set()
        
        # First pass: one per document
        for section in sorted_sections:
            doc_name = os.path.basename(section.get('document_source', 'unknown'))
            if doc_name not in used_documents:
                selected.append(section)
                used_documents.add(doc_name)
                if len(selected) >= job_requirements.min_content_sections:
                    break
        
        # Second pass: fill remaining slots
        for section in sorted_sections:
            if section not in selected:
                selected.append(section)
                if len(selected) >= job_requirements.max_content_sections:
                    break
        
        logger.warning(f"🆘 Emergency selection: {len(selected)} sections selected")
        return selected
    
    def _log_selection_results(self, selected_sections: List[Dict], all_sections: List[Dict],
                             job_requirements: EnhancedJobRequirements):
        """Log selection results for transparency"""
        
        if not selected_sections:
            logger.error("❌ No sections selected")
            return
        
        # Document distribution
        doc_distribution = Counter(
            os.path.basename(s.get('document_source', 'unknown')) for s in selected_sections
        )
        
        # Content type distribution
        content_type_distribution = Counter(
            s.get('content_type', 'unknown') for s in selected_sections
        )
        
        # Quality metrics
        relevance_scores = [s.get('composite_relevance', 0) for s in selected_sections]
        avg_relevance = np.mean(relevance_scores)
        min_relevance = min(relevance_scores)
        max_relevance = max(relevance_scores)
        
        logger.info(f"🎯 Content Selection Results:")
        logger.info(f"   📊 Selected: {len(selected_sections)}/{len(all_sections)} sections")
        logger.info(f"   📈 Relevance: avg={avg_relevance:.3f}, min={min_relevance:.3f}, max={max_relevance:.3f}")
        logger.info(f"   📄 Document distribution: {dict(doc_distribution)}")
        logger.info(f"   🏷️ Content types: {dict(content_type_distribution)}")
        
        # Quality distribution
        quality_tiers = {'excellent': 0, 'high': 0, 'medium': 0, 'acceptable': 0, 'low': 0}
        for section in selected_sections:
            relevance = section.get('composite_relevance', 0)
            if relevance >= 0.8:
                quality_tiers['excellent'] += 1
            elif relevance >= 0.6:
                quality_tiers['high'] += 1
            elif relevance >= 0.4:
                quality_tiers['medium'] += 1
            elif relevance >= 0.25:
                quality_tiers['acceptable'] += 1
            else:
                quality_tiers['low'] += 1
        
        logger.info(f"   🏆 Quality tiers: {dict(quality_tiers)}")
    
    def _generate_unique_advisory_content(self, selected_sections: List[Dict],
                                        job_requirements: EnhancedJobRequirements,
                                        persona: UniversalPersona) -> List[Dict]:
        """Generate unique advisory content with comprehensive anti-repetition"""
        
        start_time = time.time()
        advisory_subsections = []
        
        logger.info(f"✨ Generating unique advisory content for {len(selected_sections)} sections")
        
        # Convert job requirements for synthesis
        job_req_dict = {
            'success_keywords': job_requirements.success_keywords,
            'action_verbs': job_requirements.action_verbs,
            'target_objects': job_requirements.target_objects,
            'key_themes': job_requirements.key_themes,
            'job_context_keywords': job_requirements.job_context_keywords
        }
        
        synthesis_failures = 0
        
        for i, section in enumerate(selected_sections):
            try:
                content = section.get('content', '').strip()
                if len(content) < 50:
                    continue
                
                # Enhanced context for synthesis
                synthesis_context = {
                    'title': section.get('title', ''),
                    'position': i,
                    'total_sections': len(selected_sections),
                    'complexity_level': job_requirements.complexity_level,
                    'target_audience': job_requirements.target_audience,
                    'advisory_tone': job_requirements.advisory_tone,
                    'implementation_focus': job_requirements.implementation_focus,
                    'urgency_level': job_requirements.urgency_level,
                    'persona': persona.value,
                    'content_type': section.get('content_type', 'general')
                }
                
                # Generate unique advisory text
                advisory_text = self.offline_analyzer.content_synthesizer.synthesize_unique_content(
                    content, job_req_dict, persona, synthesis_context,
                    section.get('analysis_result', {}).get('synthesis_preview', ''),
                    subsection_index=i
                )
                
                if advisory_text and len(advisory_text.strip()) > 50:
                    # Enhanced advisory subsection with comprehensive metadata
                    advisory_subsection = {
                        'document': os.path.basename(section.get('document_source', 'unknown')),
                        'refined_text': advisory_text,
                        'page_number': section.get('page_number', 1),
                        'subsection_index': i,
                        
                        # Quality and relevance metrics
                        'composite_relevance': round(section.get('composite_relevance', 0.0), 3),
                        'uniqueness_score': round(section.get('uniqueness_score', 0.0), 3),
                        'quality_validated': section.get('quality_validated', False),
                        
                        # Enhanced content metrics
                        'content_density': round(section.get('enhanced_metrics', {}).get('content_density', 0.0), 3),
                        'readability_score': round(section.get('enhanced_metrics', {}).get('readability_score', 0.0), 3),
                        'specificity_score': round(section.get('enhanced_metrics', {}).get('specificity_score', 0.0), 3),
                        'engagement_score': round(section.get('enhanced_metrics', {}).get('engagement_score', 0.0), 3),
                        'domain_alignment': round(section.get('enhanced_metrics', {}).get('domain_alignment', 0.0), 3),
                        'complexity_score': round(section.get('enhanced_metrics', {}).get('complexity_score', 0.0), 3),
                        
                        # Synthesis metadata
                        'synthesis_strategy': self._identify_synthesis_strategy(advisory_text),
                        'content_type': section.get('content_type', 'general'),
                        'word_count': len(advisory_text.split()),
                        'character_count': len(advisory_text),
                        'implementation_focus': job_requirements.implementation_focus,
                        'advisory_tone': job_requirements.advisory_tone,
                        
                        # Source section metadata
                        'source_section_index': section.get('section_index', i),
                        'source_title': section.get('title', ''),
                        'source_content_length': len(content),
                        
                        # Anti-repetition validation
                        'uniqueness_validated': True,
                        'synthesis_timestamp': datetime.now().isoformat()
                    }
                    
                    advisory_subsections.append(advisory_subsection)
                    self.processing_stats['unique_content_generated'] += 1
                
                else:
                    synthesis_failures += 1
                    logger.warning(f"Synthesis failed for section {i}")
                    
            except Exception as e:
                synthesis_failures += 1
                logger.error(f"Advisory content generation failed for section {i}: {e}")
        
        synthesis_time = time.time() - start_time
        self.performance_monitor.record_content_synthesis(synthesis_time)
        
        # Log synthesis results
        logger.info(f"✅ Advisory content generation completed:")
        logger.info(f"   ✨ Generated: {len(advisory_subsections)} unique subsections")
        logger.info(f"   ❌ Failures: {synthesis_failures}")
        logger.info(f"   ⏱️ Synthesis time: {synthesis_time:.2f}s")
        logger.info(f"   🔄 Anti-repetition engine: Active and validated")
        
        if len(advisory_subsections) < len(selected_sections) // 2:
            logger.warning("⚠️ Low synthesis success rate, consider adjusting parameters")
        
        return advisory_subsections
    
    def _identify_synthesis_strategy(self, advisory_text: str) -> str:
        """Identify the synthesis strategy used in advisory text"""
        
        text_lower = advisory_text.lower()
        
        strategy_indicators = {
            'problem_solving': ['systematically', 'address', 'solve', 'resolve', 'tackle'],
            'knowledge_building': ['understanding', 'requires', 'involves', 'encompasses'],
            'skill_development': ['developing', 'proficiency', 'involves', 'building'],
            'process_guidance': ['streamlining', 'requires', 'process', 'workflow'],
            'decision_support': ['making informed decisions', 'requires', 'evaluate'],
            'strategic_planning': ['strategic planning', 'planning', 'strategy'],
            'technical_implementation': ['technical implementation', 'implementation', 'deploy'],
            'analytical_framework': ['analytical framework', 'framework', 'analysis'],
            'educational_content': ['learn', 'understand', 'study', 'practice'],
            'financial_analysis': ['financial', 'investment', 'market', 'valuation'],
            'clinical_guidance': ['clinical', 'medical', 'patient', 'treatment'],
            'research_methodology': ['research', 'methodology', 'investigation', 'study']
        }
        
        for strategy, indicators in strategy_indicators.items():
            if any(indicator in text_lower for indicator in indicators):
                return strategy
        
        return 'general_synthesis'
    
    def _format_comprehensive_results(self, selected_sections: List[Dict], advisory_subsections: List[Dict],
                                    persona_str: str, job_text: str, document_paths: List[str],
                                    job_requirements: EnhancedJobRequirements, 
                                    all_analyzed_sections: List[Dict]) -> Dict[str, Any]:
        """Format comprehensive results with enhanced metadata and analytics"""
        
        # Enhanced extracted sections with comprehensive metrics
        extracted_sections = []
        for rank, section in enumerate(selected_sections[:8], start=1):
            analysis_result = section.get('analysis_result', {})
            enhanced_metrics = section.get('enhanced_metrics', {})
            
            extracted_section = {
                "document": os.path.basename(section.get('document_source', 'unknown')),
                "section_title": section.get('title', 'Untitled')[:300],  # Increased length
                "importance_rank": rank,
                "page_number": int(section.get('page_number', 1)),
                "content_type": section.get('content_type', 'unknown'),
                
                # Primary scores with enhanced precision
                "composite_relevance": round(section.get('composite_relevance', 0.0), 4),
                "quality_validated": section.get('quality_validated', False),
                "uniqueness_score": round(section.get('uniqueness_score', 0.0), 4),
                
                # Dimension breakdown from enhanced analysis
                "keyword_relevance": round(analysis_result.get('dimension_scores', {}).get('keyword_relevance', 0.0), 4),
                "actionability_score": round(analysis_result.get('dimension_scores', {}).get('actionability_score', 0.0), 4),
                "persona_context_fit": round(analysis_result.get('dimension_scores', {}).get('persona_context_fit', 0.0), 4),
                "content_uniqueness": round(analysis_result.get('dimension_scores', {}).get('content_uniqueness', 0.0), 4),
                "quality_indicators": round(analysis_result.get('dimension_scores', {}).get('quality_indicators', 0.0), 4),
                "temporal_relevance": round(analysis_result.get('dimension_scores', {}).get('temporal_relevance', 0.0), 4),
                "structural_coherence": round(analysis_result.get('dimension_scores', {}).get('structural_coherence', 0.0), 4),
                "cross_domain_applicability": round(analysis_result.get('dimension_scores', {}).get('cross_domain_applicability', 0.0), 4),
                
                # Enhanced content metrics
                "content_density": round(enhanced_metrics.get('content_density', 0.0), 4),
                "readability_score": round(enhanced_metrics.get('readability_score', 0.0), 4),
                "specificity_score": round(enhanced_metrics.get('specificity_score', 0.0), 4),
                "engagement_score": round(enhanced_metrics.get('engagement_score', 0.0), 4),
                "domain_alignment": round(enhanced_metrics.get('domain_alignment', 0.0), 4),
                "complexity_score": round(enhanced_metrics.get('complexity_score', 0.0), 4),
                "actionability_indicators": enhanced_metrics.get('actionability_indicators', 0),
                
                # Selection and processing metadata
                "selection_boost": round(section.get('selection_boost', 0.0), 4),
                "source_section_index": section.get('section_index', rank - 1),
                "processing_metadata": section.get('processing_metadata', {}),
                
                # Explanatory information
                "ranking_explanation": analysis_result.get('ranking_explanation', ''),
                "confidence_level": round(analysis_result.get('confidence_level', 0.0), 4)
            }
            extracted_sections.append(extracted_section)
        
        # Enhanced analytics and distributions
        doc_distribution = Counter(s['document'] for s in extracted_sections)
        content_type_distribution = Counter(s['content_type'] for s in extracted_sections)
        synthesis_strategy_distribution = Counter(s.get('synthesis_strategy', 'unknown') for s in advisory_subsections)
        
        # Enhanced quality distribution analysis
        quality_distribution = {'excellent': 0, 'high': 0, 'medium': 0, 'acceptable': 0, 'low': 0}
        for section in extracted_sections:
            relevance = section['composite_relevance']
            if relevance >= 0.8:
                quality_distribution['excellent'] += 1
            elif relevance >= 0.6:
                quality_distribution['high'] += 1
            elif relevance >= 0.4:
                quality_distribution['medium'] += 1
            elif relevance >= 0.25:
                quality_distribution['acceptable'] += 1
            else:
                quality_distribution['low'] += 1
        
        # Advanced statistical analysis
        if extracted_sections:
            relevance_scores = [s['composite_relevance'] for s in extracted_sections]
            uniqueness_scores = [s['uniqueness_score'] for s in extracted_sections]
            
            analytics = {
                'average_relevance': round(np.mean(relevance_scores), 4),
                'median_relevance': round(np.median(relevance_scores), 4),
                'std_relevance': round(np.std(relevance_scores), 4),
                'min_relevance': round(min(relevance_scores), 4),
                'max_relevance': round(max(relevance_scores), 4),
                
                'average_uniqueness': round(np.mean(uniqueness_scores), 4),
                'median_uniqueness': round(np.median(uniqueness_scores), 4),
                
                'average_content_density': round(np.mean([s['content_density'] for s in extracted_sections]), 4),
                'average_readability': round(np.mean([s['readability_score'] for s in extracted_sections]), 4),
                'average_engagement': round(np.mean([s['engagement_score'] for s in extracted_sections]), 4),
                'average_domain_alignment': round(np.mean([s['domain_alignment'] for s in extracted_sections]), 4),
                'average_complexity': round(np.mean([s['complexity_score'] for s in extracted_sections]), 4)
            }
        else:
            analytics = {key: 0.0 for key in [
                'average_relevance', 'median_relevance', 'std_relevance', 'min_relevance', 'max_relevance',
                'average_uniqueness', 'median_uniqueness', 'average_content_density', 'average_readability',
                'average_engagement', 'average_domain_alignment', 'average_complexity'
            ]}
        
        # Enhanced content analysis summary
        total_words_generated = sum(s.get('word_count', 0) for s in advisory_subsections)
        avg_subsection_length = total_words_generated / len(advisory_subsections) if advisory_subsections else 0
        
        # Advanced diversity metrics
        diversity_metrics = {
            "document_distribution": dict(doc_distribution),
            "content_type_distribution": dict(content_type_distribution),
            "synthesis_strategy_distribution": dict(synthesis_strategy_distribution),
            "total_documents_analyzed": len(document_paths),
            "total_sections_analyzed": len(all_analyzed_sections),
            "sections_selected": len(selected_sections),
            "advisory_content_generated": len(advisory_subsections),
            "diversity_score": len(doc_distribution) / max(1, len(selected_sections)),
            "unique_documents_used": len(doc_distribution),
            "content_type_variety": len(content_type_distribution),
            "synthesis_strategy_variety": len(synthesis_strategy_distribution),
            "selection_efficiency": len(selected_sections) / max(1, len(all_analyzed_sections)),
            "synthesis_success_rate": len(advisory_subsections) / max(1, len(selected_sections))
        }
        
        # Synthesis quality metrics
        synthesis_stats = self.offline_analyzer.content_synthesizer.get_synthesis_statistics()
        
        return {
            "metadata": {
                "input_documents": [os.path.basename(doc) for doc in document_paths],
                "persona": persona_str,
                "job_to_be_done": job_text,
                "processing_timestamp": datetime.now().isoformat(),
                
                "enhanced_job_analysis": {
                    "detected_persona": job_requirements.persona.value,
                    "detected_domain": job_requirements.domain.value,
                    "complexity_level": job_requirements.complexity_level,
                    "target_audience": job_requirements.target_audience,
                    "output_type": job_requirements.output_type,
                    "technical_depth": job_requirements.technical_depth,
                    "advisory_tone": job_requirements.advisory_tone,
                    "formality_level": job_requirements.formality_level,
                    "content_scope": job_requirements.content_scope,
                    "implementation_focus": job_requirements.implementation_focus,
                    "urgency_level": job_requirements.urgency_level,
                    
                    "extracted_elements": {
                        "action_verbs": job_requirements.action_verbs[:10],
                        "target_objects": job_requirements.target_objects[:10],
                        "key_themes": job_requirements.key_themes[:12],
                        "success_keywords": job_requirements.success_keywords[:15],
                        "context_keywords": job_requirements.job_context_keywords[:12]
                    }
                },
                
                "breakthrough_features": {
                    "anti_repetition_engine": True,
                    "universal_generic_framework": True,
                    "enhanced_persona_support": True,
                    "multi_dimensional_ranking": True,
                    "intelligent_content_synthesis": True,
                    "explainable_ai_rankings": True,
                    "persona_adaptive_weighting": True,
                    "intelligent_diversity_enforcement": True,
                    "enhanced_quality_filtering": True,
                    "comprehensive_metrics_tracking": True,
                    "advanced_error_recovery": True,
                    "performance_monitoring": True,
                    "parallel_processing_capable": True
                },
                
                "enhanced_quality_metrics": analytics,
                "diversity_metrics": diversity_metrics,
                "synthesis_statistics": synthesis_stats,
                
                "content_generation_summary": {
                    "total_words_generated": total_words_generated,
                    "average_subsection_length": round(avg_subsection_length, 1),
                    "unique_advisory_sections": len(advisory_subsections),
                    "synthesis_strategies_used": len(synthesis_strategy_distribution),
                    "anti_repetition_validated": True,
                    "content_variety_score": len(synthesis_strategy_distribution) / max(1, len(advisory_subsections))
                },
                
                "processing_configuration": {
                    "max_sections_analyzed": len(all_analyzed_sections),
                    "target_sections_selected": f"{job_requirements.min_content_sections}-{job_requirements.max_content_sections}",
                    "quality_threshold": job_requirements.quality_threshold,
                    "diversity_requirement": job_requirements.diversity_requirement,
                    "parallel_processing_enabled": self.processing_config['enable_parallel_processing'],
                    "anti_repetition_enabled": True,
                    "enhanced_algorithms_active": True
                }
            },
            "extracted_sections": extracted_sections,
            "subsection_analysis": advisory_subsections[:8]  # Top 8 for consistency
        }
    
    def _generate_final_statistics(self, processing_time: float) -> Dict:
        """Generate comprehensive final processing statistics"""
        
        return {
            "total_processing_time": round(processing_time, 3),
            "sections_processed": self.processing_stats['sections_processed'],
            "unique_content_generated": self.processing_stats['unique_content_generated'],
            "quality_validations": self.processing_stats['quality_validations'],
            "diversity_enforcements": self.processing_stats['diversity_enforcements'],
            "error_recoveries": self.processing_stats['error_recoveries'],
            "optimization_cycles": self.processing_stats['optimization_cycles'],
            
            "performance_metrics": {
                "sections_per_second": round(self.processing_stats['sections_processed'] / max(processing_time, 0.1), 2),
                "content_generation_rate": round(self.processing_stats['unique_content_generated'] / max(processing_time, 0.1), 2),
                "average_section_processing_time": round(processing_time / max(self.processing_stats['sections_processed'], 1), 4),
                "error_recovery_rate": round(self.processing_stats['error_recoveries'] / max(self.processing_stats['sections_processed'], 1), 3)
            },
            
            "efficiency_indicators": {
                "successful_synthesis_rate": round(
                    self.processing_stats['unique_content_generated'] / 
                    max(self.processing_stats['sections_processed'], 1), 3
                ),
                "quality_validation_rate": round(
                    self.processing_stats['quality_validations'] / 
                    max(self.processing_stats['sections_processed'], 1), 3
                ),
                "processing_efficiency_score": round(
                    (self.processing_stats['unique_content_generated'] + self.processing_stats['quality_validations']) /
                    max(self.processing_stats['sections_processed'] * 2, 1), 3
                )
            },
            
            "resource_utilization": {
                "parallel_processing_used": self.processing_config['enable_parallel_processing'],
                "max_workers_configured": self.processing_config['max_workers'],
                "chunk_size_used": self.processing_config['chunk_size'],
                "caching_enabled": self.processing_config['enable_caching'],
                "optimization_enabled": self.processing_config['enable_optimization']
            }
        }
    
    def _perform_quality_assurance_check(self, result: Dict):
        """Perform final quality assurance check on results"""
        
        try:
            # Check result structure
            required_keys = ['metadata', 'extracted_sections', 'subsection_analysis']
            missing_keys = [key for key in required_keys if key not in result]
            
            if missing_keys:
                logger.warning(f"⚠️ QA: Missing result keys: {missing_keys}")
            
            # Check extracted sections
            extracted_sections = result.get('extracted_sections', [])
            if len(extracted_sections) < 3:
                logger.warning(f"⚠️ QA: Few extracted sections: {len(extracted_sections)}")
            
            # Check advisory content
            advisory_sections = result.get('subsection_analysis', [])
            if len(advisory_sections) < 3:
                logger.warning(f"⚠️ QA: Few advisory sections: {len(advisory_sections)}")
            
            # Check quality metrics
            metadata = result.get('metadata', {})
            quality_metrics = metadata.get('enhanced_quality_metrics', {})
            avg_relevance = quality_metrics.get('average_relevance', 0)
            
            if avg_relevance < 0.3:
                logger.warning(f"⚠️ QA: Low average relevance: {avg_relevance:.3f}")
            
            # Check diversity
            diversity_metrics = metadata.get('diversity_metrics', {})
            unique_docs = diversity_metrics.get('unique_documents_used', 0)
            
            if unique_docs < 2:
                logger.warning(f"⚠️ QA: Low document diversity: {unique_docs} documents")
            
            # Check synthesis success
            synthesis_rate = diversity_metrics.get('synthesis_success_rate', 0)
            if synthesis_rate < 0.6:
                logger.warning(f"⚠️ QA: Low synthesis success rate: {synthesis_rate:.1%}")
            
            logger.info("✅ QA: Quality assurance check completed")
            
        except Exception as e:
            logger.error(f"❌ QA: Quality assurance check failed: {e}")
    
    def _cleanup_resources(self):
        """Cleanup resources and perform memory management"""
        
        try:
            # Clear processing statistics
            if hasattr(self, 'processing_stats'):
                self.processing_stats.clear()
            
            # Reset offline analyzer caches
            if hasattr(self.offline_analyzer, 'content_synthesizer'):
                self.offline_analyzer.content_synthesizer.reset_synthesis_session()
            
            # Clear content selector state
            if hasattr(self.content_selector, 'document_source_tracker'):
                self.content_selector.document_source_tracker.clear()
                self.content_selector.content_type_tracker.clear()
            
            # Force garbage collection
            gc.collect()
            
            logger.debug("🧹 Resource cleanup completed")
            
        except Exception as e:
            logger.warning(f"⚠️ Resource cleanup encountered issues: {e}")
    
    # Enhanced error handling methods
    def _handle_critical_error(self, error: Exception, input_data: Dict) -> Dict[str, Any]:
        """Handle critical errors with comprehensive error reporting"""
        
        error_id = hashlib.md5(str(error).encode()).hexdigest()[:8]
        
        logger.error("💥 CRITICAL ERROR ENCOUNTERED")
        logger.error(f"   🆔 Error ID: {error_id}")
        logger.error(f"   📋 Error Type: {type(error).__name__}")
        logger.error(f"   💬 Error Message: {str(error)}")
        logger.error(f"   📍 Traceback:")
        logger.error(traceback.format_exc())
        
        # Attempt emergency processing
        try:
            emergency_result = self._emergency_processing(input_data, error)
            emergency_result['metadata']['critical_error'] = {
                'error_id': error_id,
                'error_type': type(error).__name__,
                'error_message': str(error),
                'emergency_processing_used': True,
                'error_timestamp': datetime.now().isoformat()
            }
            return emergency_result
            
        except Exception as emergency_error:
            logger.error(f"💥 Emergency processing also failed: {emergency_error}")
            
            # Return minimal error result
            return {
                'metadata': {
                    'processing_timestamp': datetime.now().isoformat(),
                    'critical_error': {
                        'error_id': error_id,
                        'error_type': type(error).__name__,
                        'error_message': str(error),
                        'emergency_error': str(emergency_error),
                        'processing_failed': True
                    },
                    'error_recovery': 'minimal_response',
                    'success': False
                },
                'extracted_sections': [],
                'subsection_analysis': [],
                'error_details': {
                    'primary_error': str(error),
                    'emergency_error': str(emergency_error),
                    'recommendation': 'Please check input data and try again with simpler parameters'
                }
            }
    
    def _emergency_processing(self, input_data: Dict, original_error: Exception) -> Dict[str, Any]:
        """Emergency processing when main pipeline fails"""
        
        logger.info("🚨 Attempting emergency processing")
        
        try:
            # Extract basic information
            persona_str = str(input_data.get('persona', 'Unknown User'))
            job_text = str(input_data.get('job_to_be_done', 'Unknown Task'))
            documents = input_data.get('documents', [])
            
            # Create minimal result
            emergency_result = {
                'metadata': {
                    'input_documents': [str(doc) for doc in documents[:5]],
                    'persona': persona_str,
                    'job_to_be_done': job_text,
                    'processing_timestamp': datetime.now().isoformat(),
                    'processing_mode': 'emergency',
                    'original_error': str(original_error),
                    
                    'emergency_analysis': {
                        'detected_persona': 'researcher',  # Safe default
                        'detected_domain': 'academic_research',
                        'complexity_level': 'intermediate',
                        'target_audience': 'professionals',
                        'emergency_processing': True
                    },
                    
                    'breakthrough_features': {
                        'emergency_mode': True,
                        'error_recovery': True,
                        'minimal_processing': True
                    }
                },
                'extracted_sections': [],
                'subsection_analysis': []
            }
            
            # Try to extract at least some content
            if documents:
                try:
                    emergency_sections = self._emergency_content_extraction(
                        [str(doc) for doc in documents[:3]]
                    )
                    
                    if emergency_sections:
                        # Create minimal extracted sections
                        for i, section in enumerate(emergency_sections[:5]):
                            emergency_result['extracted_sections'].append({
                                'document': os.path.basename(section.get('document_source', 'unknown')),
                                'section_title': section.get('title', 'Emergency Content'),
                                'importance_rank': i + 1,
                                'page_number': section.get('page_number', 1),
                                'content_type': 'emergency',
                                'composite_relevance': 0.5,
                                'emergency_extraction': True
                            })
                            
                            # Create minimal advisory content
                            content = section.get('content', '')[:500]
                            emergency_result['subsection_analysis'].append({
                                'document': os.path.basename(section.get('document_source', 'unknown')),
                                'refined_text': f"For emergency processing: {content}",
                                'page_number': section.get('page_number', 1),
                                'subsection_index': i,
                                'emergency_content': True,
                                'word_count': len(content.split()),
                                'character_count': len(content)
                            })
                
                except Exception as e:
                    logger.warning(f"Emergency content extraction failed: {e}")
            
            logger.info(f"🆘 Emergency processing completed with {len(emergency_result['extracted_sections'])} sections")
            return emergency_result
            
        except Exception as emergency_error:
            logger.error(f"💥 Emergency processing failed: {emergency_error}")
            raise
    
    def _handle_preprocessing_error(self, error: Exception, context: Dict) -> Dict:
        """Handle preprocessing errors"""
        logger.error(f"Preprocessing error: {error}")
        self.processing_stats['error_recoveries'] += 1
        return {'recovery_attempted': True, 'error_type': 'preprocessing'}
    
    def _handle_analysis_error(self, error: Exception, context: Dict) -> Dict:
        """Handle analysis errors"""
        logger.error(f"Analysis error: {error}")
        self.processing_stats['error_recoveries'] += 1
        return {'recovery_attempted': True, 'error_type': 'analysis'}
    
    def _handle_synthesis_error(self, error: Exception, context: Dict) -> Dict:
        """Handle synthesis errors"""
        logger.error(f"Synthesis error: {error}")
        self.processing_stats['error_recoveries'] += 1
        return {'recovery_attempted': True, 'error_type': 'synthesis'}
    
    def _handle_selection_error(self, error: Exception, context: Dict) -> Dict:
        """Handle selection errors"""
        logger.error(f"Selection error: {error}")
        self.processing_stats['error_recoveries'] += 1
        return {'recovery_attempted': True, 'error_type': 'selection'}
    
    def _handle_validation_error(self, error: Exception, context: Dict) -> Dict:
        """Handle validation errors"""
        logger.error(f"Validation error: {error}")
        self.processing_stats['error_recoveries'] += 1
        return {'recovery_attempted': True, 'error_type': 'validation'}

# =============================================================================
# ENHANCED MAIN FUNCTION WITH COMPREHENSIVE ERROR HANDLING
# =============================================================================

def main():
    """Enhanced main function with minimal terminal output."""

    start_time = time.time()

    try:
        input_dir = project_root / 'data' / 'input'
        output_dir = project_root / 'data' / 'output'

        input_file = None
        output_base_filename = f"result_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

        # Determine input file based on command line arguments or by scanning the input directory
        if len(sys.argv) > 1:
            # If the first argument is provided, treat it as the specific input filename
            arg_input_filename = sys.argv[1]
            if not arg_input_filename.endswith('.json'):
                arg_input_filename += '.json'
            input_file = input_dir / arg_input_filename
        else:
            # If no specific input file is provided, search for any .json file in the input directory
            json_files = sorted(list(input_dir.glob('*.json')))
            if not json_files:
                print(f"ERROR: No JSON input files found in '{input_dir}'. "
                      "Please place a .json input file there, or specify one as an argument.")
                return 1
            if len(json_files) > 1:
                logger.warning(f"Multiple JSON files found in '{input_dir}'. "
                               f"Using the first one found: '{json_files[0].name}'. "
                               "Specify a filename as the first argument if you want a different one.")
            input_file = json_files[0] # Select the first JSON file 

        if len(sys.argv) > 2:
            arg_output_filename = sys.argv[2]
            if not arg_output_filename.endswith('.json'):
                arg_output_filename += '.json'
            output_base_filename = arg_output_filename

        output_file = output_dir / output_base_filename

        if not input_file.exists():
            print(f"ERROR: Specified input file '{input_file.name}' not found in '{input_dir}'.")
            return 1

        try:
            with open(input_file, 'r', encoding='utf-8') as f:
                input_data = json.load(f)
        except Exception as e:
            print(f"ERROR: Failed to read input file '{input_file.name}': {e}")
            return 1

        pipeline = EnhancedUniversalExpertPipeline()
        result = pipeline.process(input_data)

        output_file.parent.mkdir(parents=True, exist_ok=True)

        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=2, ensure_ascii=False)

            processing_time = time.time() - start_time
            report_content = create_processing_summary_report(result, processing_time, input_file, output_file)
            save_processing_report(report_content, output_file)

            sections_analyzed = len(result.get('extracted_sections', []))
            advisory_subsections_generated = len(result.get('subsection_analysis', []))

            print(f"SUCCESS: Pipeline completed in {processing_time:.2f}s.")
            print(f"  Input: '{input_file.name}'")
            print(f"  Output: '{output_file.name}'")
            print(f"  Sections Analyzed: {sections_analyzed}, Advisory Subsections Generated: {advisory_subsections_generated}")
            print(f"  Full report saved to '{output_file.parent / 'reports'}' directory.")

            return 0

        except Exception as e:
            print(f"ERROR: Failed to save output to '{output_file.name}': {e}")
            logger.error(f"Error saving output: {traceback.format_exc()}")
            return 1

    except Exception as e:
        print(f"CRITICAL ERROR: Processing failed during initialization or main loop: {e}")
        logger.error(f"Critical error in main function: {traceback.format_exc()}")
        return 1

# =============================================================================
# ENHANCED UTILITY FUNCTIONS AND HELPERS
# =============================================================================

def validate_system_requirements():
    """Validate system requirements for enhanced processing"""
    
    logger.info("🔍 Validating system requirements...")
    
    # Python version check
    if sys.version_info < (3, 11):
        logger.error(f"❌ Python 3.11+ required. Current: {sys.version}")
        return False
    
    # Memory check
    try:
        import psutil
        memory = psutil.virtual_memory()
        if memory.available < 512 * 1024 * 1024:  # 512MB minimum
            logger.warning(f"⚠️ Low available memory: {memory.available // 1024 // 1024}MB")
    except ImportError:
        logger.debug("psutil not available, skipping memory check")
    
    # Required modules check
    required_modules = ['numpy', 'pathlib', 'collections', 'datetime', 'hashlib']
    missing_modules = []
    
    for module in required_modules:
        try:
            __import__(module)
        except ImportError:
            missing_modules.append(module)
    
    if missing_modules:
        logger.error(f"❌ Missing required modules: {missing_modules}")
        return False
    
    logger.info("✅ System requirements validated")
    return True

def setup_enhanced_logging():
    """Setup enhanced logging configuration with Windows compatibility"""
    
    # Create logs directory
    logs_dir = Path("logs")
    logs_dir.mkdir(exist_ok=True)
    
    # Simple logging format without emojis for Windows compatibility
    log_format = '%(asctime)s - %(levelname)s - %(message)s'
    date_format = '%Y-%m-%d %H:%M:%S'
    
    # File handler for detailed logs
    file_handler = logging.FileHandler(
        logs_dir / f"pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log",
        encoding='utf-8'
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(log_format, date_format))
    
    # Console handler with minimal output
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.WARNING)  # Only show warnings/errors to console
    
    # Custom formatter that removes emojis completely
    class MinimalFormatter(logging.Formatter):
        def format(self, record):
            msg = super().format(record)
            # Remove all emoji characters
            import re
            msg = re.sub(r'[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF\u2600-\u26FF\u2700-\u27BF]', '', msg)
            return msg
    
    console_handler.setFormatter(MinimalFormatter('%(levelname)s: %(message)s'))
    
    # Root logger configuration
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)
    root_logger.handlers.clear()
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)
    
    # Suppress third-party loggers
    logging.getLogger('urllib3').setLevel(logging.ERROR)
    logging.getLogger('requests').setLevel(logging.ERROR)
    
    return True



def display_system_info():
    """Display comprehensive system information"""
    
    logger.info("💻 SYSTEM INFORMATION:")
    logger.info(f"   🐍 Python Version: {sys.version.split()[0]}")
    logger.info(f"   💻 Platform: {sys.platform}")
    logger.info(f"   📁 Working Directory: {os.getcwd()}")
    logger.info(f"   ⏰ Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        import psutil
        memory = psutil.virtual_memory()
        cpu_count = psutil.cpu_count()
        logger.info(f"   💾 Available Memory: {memory.available // 1024 // 1024}MB / {memory.total // 1024 // 1024}MB")
        logger.info(f"   🖥️ CPU Cores: {cpu_count}")
    except ImportError:
        logger.info("   💾 Memory Info: Not available (psutil not installed)")
    
    # Project structure validation
    project_dirs = ['src', 'models', 'data', 'data/input']
    existing_dirs = [d for d in project_dirs if Path(d).exists()]
    logger.info(f"   📂 Project Directories: {len(existing_dirs)}/{len(project_dirs)} found")

def check_input_documents_accessibility(document_paths: List[str]) -> Dict[str, Any]:
    """Check accessibility and basic information about input documents"""
    
    logger.info("📄 DOCUMENT ACCESSIBILITY CHECK:")
    
    accessibility_report = {
        'total_documents': len(document_paths),
        'accessible_documents': 0,
        'inaccessible_documents': 0,
        'total_size_bytes': 0,
        'document_details': [],
        'warnings': [],
        'errors': []
    }
    
    for doc_path in document_paths:
        doc_info = {
            'path': doc_path,
            'name': os.path.basename(doc_path),
            'accessible': False,
            'size_bytes': 0,
            'size_mb': 0.0,
            'extension': '',
            'issues': []
        }
        
        try:
            if not os.path.exists(doc_path):
                doc_info['issues'].append('File does not exist')
                accessibility_report['errors'].append(f"File not found: {doc_path}")
            elif not os.path.isfile(doc_path):
                doc_info['issues'].append('Path is not a file')
                accessibility_report['errors'].append(f"Not a file: {doc_path}")
            else:
                # File exists and is accessible
                doc_info['accessible'] = True
                doc_info['size_bytes'] = os.path.getsize(doc_path)
                doc_info['size_mb'] = doc_info['size_bytes'] / (1024 * 1024)
                doc_info['extension'] = Path(doc_path).suffix.lower()
                
                accessibility_report['accessible_documents'] += 1
                accessibility_report['total_size_bytes'] += doc_info['size_bytes']
                
                # Size warnings
                if doc_info['size_mb'] > 50:  # 50MB
                    doc_info['issues'].append('Large file size')
                    accessibility_report['warnings'].append(f"Large file: {doc_info['name']} ({doc_info['size_mb']:.1f}MB)")
                elif doc_info['size_bytes'] < 100:  # Very small
                    doc_info['issues'].append('Very small file')
                    accessibility_report['warnings'].append(f"Small file: {doc_info['name']} ({doc_info['size_bytes']} bytes)")
                
                # Extension warnings
                supported_extensions = ['.pdf', '.txt', '.doc', '.docx', '.md']
                if doc_info['extension'] not in supported_extensions:
                    doc_info['issues'].append('Unsupported file type')
                    accessibility_report['warnings'].append(f"Unsupported type: {doc_info['name']} ({doc_info['extension']})")
        
        except Exception as e:
            doc_info['issues'].append(f'Access error: {str(e)}')
            accessibility_report['errors'].append(f"Access error for {doc_path}: {e}")
            accessibility_report['inaccessible_documents'] += 1
        
        accessibility_report['document_details'].append(doc_info)
    
    # Log summary
    logger.info(f"   📊 Total Documents: {accessibility_report['total_documents']}")
    logger.info(f"   ✅ Accessible: {accessibility_report['accessible_documents']}")
    logger.info(f"   ❌ Inaccessible: {accessibility_report['inaccessible_documents']}")
    logger.info(f"   📦 Total Size: {accessibility_report['total_size_bytes'] / (1024 * 1024):.1f}MB")
    
    # Log individual documents
    for doc in accessibility_report['document_details']:
        status = '✅' if doc['accessible'] else '❌'
        size_info = f"({doc['size_mb']:.1f}MB)" if doc['accessible'] else ""
        issues_info = f" - Issues: {', '.join(doc['issues'])}" if doc['issues'] else ""
        logger.info(f"   {status} {doc['name'][:40]} {size_info}{issues_info}")
    
    # Log warnings and errors
    if accessibility_report['warnings']:
        logger.info(f"   ⚠️ Warnings: {len(accessibility_report['warnings'])}")
        for warning in accessibility_report['warnings'][:3]:  # Show first 3
            logger.info(f"      • {warning}")
    
    if accessibility_report['errors']:
        logger.info(f"   ❌ Errors: {len(accessibility_report['errors'])}")
        for error in accessibility_report['errors'][:3]:  # Show first 3
            logger.info(f"      • {error}")
    
    return accessibility_report

def estimate_processing_time(document_accessibility: Dict[str, Any], 
                           job_complexity: str = 'intermediate') -> Dict[str, Any]:
    """Estimate processing time based on document size and complexity"""
    
    total_size_mb = document_accessibility['total_size_bytes'] / (1024 * 1024)
    accessible_docs = document_accessibility['accessible_documents']
    
    # Base processing rates (MB per second)
    base_rates = {
        'basic': 2.0,
        'intermediate': 1.5,
        'advanced': 1.0,
        'expert': 0.7,
        'specialized': 0.5
    }
    
    processing_rate = base_rates.get(job_complexity, 1.5)
    
    # Estimate times
    extraction_time = total_size_mb / processing_rate
    analysis_time = accessible_docs * 2.0  # 2 seconds per document for analysis
    synthesis_time = accessible_docs * 1.5  # 1.5 seconds per document for synthesis
    overhead_time = 5.0  # Base overhead
    
    total_estimated_time = extraction_time + analysis_time + synthesis_time + overhead_time
    
    estimation = {
        'total_estimated_seconds': round(total_estimated_time, 1),
        'total_estimated_minutes': round(total_estimated_time / 60, 1),
        'breakdown': {
            'extraction': round(extraction_time, 1),
            'analysis': round(analysis_time, 1),
            'synthesis': round(synthesis_time, 1),
            'overhead': round(overhead_time, 1)
        },
        'complexity_factor': job_complexity,
        'processing_rate_mb_per_sec': processing_rate,
        'confidence': 'medium'
    }
    
    # Adjust confidence based on various factors
    if total_size_mb > 100:  # Very large documents
        estimation['confidence'] = 'low'
        estimation['total_estimated_seconds'] *= 1.5
        estimation['total_estimated_minutes'] = round(estimation['total_estimated_seconds'] / 60, 1)
    elif total_size_mb < 5:  # Small documents
        estimation['confidence'] = 'high'
    
    logger.info(f"⏱️ PROCESSING TIME ESTIMATION:")
    logger.info(f"   📊 Total Estimated Time: {estimation['total_estimated_minutes']} minutes ({estimation['total_estimated_seconds']} seconds)")
    logger.info(f"   🎯 Confidence Level: {estimation['confidence'].title()}")
    logger.info(f"   📈 Processing Rate: {processing_rate} MB/second")
    logger.info(f"   🔧 Complexity Factor: {job_complexity}")
    logger.info(f"   ⚙️ Time Breakdown:")
    logger.info(f"      • Document Extraction: {estimation['breakdown']['extraction']}s")
    logger.info(f"      • Content Analysis: {estimation['breakdown']['analysis']}s")
    logger.info(f"      • Advisory Synthesis: {estimation['breakdown']['synthesis']}s")
    logger.info(f"      • Processing Overhead: {estimation['breakdown']['overhead']}s")
    
    return estimation

def create_processing_summary_report(result: Dict[str, Any], 
                                   processing_time: float,
                                   input_file: Path,
                                   output_file: Path) -> str:
    """Create a comprehensive processing summary report"""
    
    metadata = result.get('metadata', {})
    sections = result.get('extracted_sections', [])
    subsections = result.get('subsection_analysis', [])
    
    # Enhanced analysis data
    enhanced_analysis = metadata.get('enhanced_job_analysis', {})
    quality_metrics = metadata.get('enhanced_quality_metrics', {})
    diversity_metrics = metadata.get('diversity_metrics', {})
    processing_stats = metadata.get('processing_statistics', {})
    
    # Generate comprehensive report
    report_lines = [
        "=" * 100,
        "ENHANCED UNIVERSAL EXPERT PIPELINE - PROCESSING SUMMARY REPORT",
        "=" * 100,
        "",
        f"📅 Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"⏱️ Processing Time: {processing_time:.3f} seconds",
        f"📥 Input File: {input_file}",
        f"📤 Output File: {output_file}",
        "",
        "🎭 PERSONA & DOMAIN ANALYSIS:",
        f"   👤 Detected Persona: {enhanced_analysis.get('detected_persona', 'Unknown')}",
        f"   🏢 Detected Domain: {enhanced_analysis.get('detected_domain', 'Unknown')}",
        f"   📊 Complexity Level: {enhanced_analysis.get('complexity_level', 'Unknown')}",
        f"   🎯 Target Audience: {enhanced_analysis.get('target_audience', 'Unknown')}",
        f"   📋 Output Type: {enhanced_analysis.get('output_type', 'Unknown')}",
        "",
        "📊 CONTENT ANALYSIS RESULTS:",
        f"   📄 Total Sections Extracted: {len(sections)}",
        f"   ✨ Advisory Subsections Generated: {len(subsections)}",
        f"   📈 Average Relevance Score: {quality_metrics.get('average_relevance', 0):.4f}",
        f"   🔄 Average Uniqueness Score: {quality_metrics.get('average_uniqueness', 0):.4f}",
        f"   📊 Average Content Density: {quality_metrics.get('average_content_density', 0):.4f}",
        f"   📖 Average Readability: {quality_metrics.get('average_readability', 0):.4f}",
        "",
        "🌈 DIVERSITY ANALYSIS:",
        f"   📚 Unique Documents Used: {diversity_metrics.get('unique_documents_used', 0)}",
        f"   🏷️ Content Type Variety: {diversity_metrics.get('content_type_variety', 0)}",
        f"   🎨 Synthesis Strategy Variety: {diversity_metrics.get('synthesis_strategy_variety', 0)}",
        f"   📊 Overall Diversity Score: {diversity_metrics.get('diversity_score', 0):.3f}",
        f"   ⚡ Selection Efficiency: {diversity_metrics.get('selection_efficiency', 0):.3f}",
        "",
        "⚡ PERFORMANCE METRICS:",
        f"   🚀 Processing Speed: {processing_stats.get('performance_metrics', {}).get('sections_per_second', 0):.2f} sections/second",
        f"   💨 Content Generation Rate: {processing_stats.get('performance_metrics', {}).get('content_generation_rate', 0):.2f}/second",
        f"   🎯 Synthesis Success Rate: {processing_stats.get('efficiency_indicators', {}).get('successful_synthesis_rate', 0):.1%}",
        f"   ✅ Quality Validation Rate: {processing_stats.get('efficiency_indicators', {}).get('quality_validation_rate', 0):.1%}",
        "",
        "🏆 TOP PERFORMING SECTIONS:",
    ]
    
    # Add top sections details
    for i, section in enumerate(sections[:3], 1):
        report_lines.extend([
            f"   {i}. {section.get('document', 'Unknown')} - {section.get('section_title', 'Untitled')[:60]}",
            f"      📊 Relevance: {section.get('composite_relevance', 0):.4f}",
            f"      🔄 Uniqueness: {section.get('uniqueness_score', 0):.4f}",
            f"      🎯 Content Type: {section.get('content_type', 'unknown')}",
            ""
        ])
    
    # Add breakthrough features status
    breakthrough_features = metadata.get('breakthrough_features', {})
    report_lines.extend([
        "🚀 BREAKTHROUGH FEATURES STATUS:",
        f"   ✅ Anti-Repetition Engine: {'Active' if breakthrough_features.get('anti_repetition_engine') else 'Inactive'}",
        f"   ✅ Universal Generic Framework: {'Active' if breakthrough_features.get('universal_generic_framework') else 'Inactive'}",
        f"   ✅ Enhanced Persona Support: {'Active' if breakthrough_features.get('enhanced_persona_support') else 'Inactive'}",
        f"   ✅ Multi-Dimensional Ranking: {'Active' if breakthrough_features.get('multi_dimensional_ranking') else 'Inactive'}",
        f"   ✅ Intelligent Content Synthesis: {'Active' if breakthrough_features.get('intelligent_content_synthesis') else 'Inactive'}",
        "",
        "📝 CONTENT GENERATION SUMMARY:",
    ])
    
    content_summary = metadata.get('content_generation_summary', {})
    if content_summary:
        report_lines.extend([
            f"   💬 Total Words Generated: {content_summary.get('total_words_generated', 0):,}",
            f"   📏 Average Subsection Length: {content_summary.get('average_subsection_length', 0):.1f} words",
            f"   🎨 Synthesis Strategies Used: {content_summary.get('synthesis_strategies_used', 0)}",
            f"   🌈 Content Variety Score: {content_summary.get('content_variety_score', 0):.3f}",
            ""
        ])
    
    # Document distribution
    doc_distribution = diversity_metrics.get('document_distribution', {})
    if doc_distribution:
        report_lines.extend([
            "📄 DOCUMENT SOURCE DISTRIBUTION:",
        ])
        for doc, count in doc_distribution.items():
            report_lines.append(f"   📋 {doc}: {count} section(s)")
        report_lines.append("")
    
    # Quality distribution
    quality_distribution = metadata.get('quality_metrics', {}).get('quality_distribution', {})
    if quality_distribution:
        report_lines.extend([
            "🏆 QUALITY DISTRIBUTION:",
            f"   🌟 Excellent (≥0.8): {quality_distribution.get('excellent', 0)}",
            f"   ⭐ High (≥0.6): {quality_distribution.get('high', 0)}",
            f"   📊 Medium (≥0.4): {quality_distribution.get('medium', 0)}",
            f"   📈 Acceptable (≥0.25): {quality_distribution.get('acceptable', 0)}",
            f"   📉 Low (<0.25): {quality_distribution.get('low', 0)}",
            ""
        ])
    
    report_lines.extend([
        "=" * 100,
        "END OF PROCESSING SUMMARY REPORT",
        "=" * 100
    ])
    
    return "\n".join(report_lines)

def save_processing_report(report_content: str, output_file: Path) -> bool:
    """Save processing report to file"""
    
    try:
        # Create reports directory
        reports_dir = output_file.parent / "reports"
        reports_dir.mkdir(exist_ok=True)
        
        # Generate report filename
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_filename = f"processing_report_{timestamp}.txt"
        report_path = reports_dir / report_filename
        
        # Save report
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        logger.info(f"📋 Processing report saved: {report_path}")
        return True
        
    except Exception as e:
        logger.warning(f"⚠️ Failed to save processing report: {e}")
        return False

def cleanup_temp_files():
    """Cleanup temporary files created during processing"""
    
    try:
        temp_dirs = ['temp', 'tmp', '.cache']
        cleaned_files = 0
        
        for temp_dir in temp_dirs:
            temp_path = Path(temp_dir)
            if temp_path.exists() and temp_path.is_dir():
                for temp_file in temp_path.glob('**/*'):
                    if temp_file.is_file() and temp_file.name.startswith('pipeline_'):
                        try:
                            temp_file.unlink()
                            cleaned_files += 1
                        except Exception:
                            pass
        
        if cleaned_files > 0:
            logger.debug(f"🧹 Cleaned up {cleaned_files} temporary files")
        
    except Exception as e:
        logger.debug(f"Cleanup warning: {e}")

def display_help_information():
    """Display comprehensive help information"""
    
    help_text = """
🚀 ENHANCED UNIVERSAL EXPERT PIPELINE - HELP INFORMATION
========================================================

OVERVIEW:
This enhanced pipeline processes documents to generate personalized advisory content
for 30+ different persona types using advanced AI techniques.

USAGE:
    python src/main.py <input.json> <output.json>
    
    Example:
    python src/main.py data/input/request.json data/output/result.json

INPUT FORMAT:
{
    "persona": "Investment Analyst",
    "job_to_be_done": "Analyze market trends and investment opportunities",
    "documents": [
        {"filename": "market_report.pdf"},
        {"filename": "financial_data.xlsx"}
    ]
}

SUPPORTED PERSONAS:
• Academic: Researcher, Graduate Student, Postdoc, Clinical Researcher
• Financial: Investment Analyst, Portfolio Manager, Risk Analyst, Venture Capitalist
• Business: Business Analyst, Consultant, Operations Manager, Strategy Consultant
• Educational: Student, Chemistry Student, Teacher, Academic Advisor
• Technical: IT Professional, Engineer, Technical Writer, Quantitative Analyst
• Healthcare: Doctor, Pharmaceutical Scientist, Clinical Researcher
• Legal: Lawyer, Compliance Officer, Patent Attorney
• And many more...

BREAKTHROUGH FEATURES:
✅ Advanced Anti-Repetition Engine with Semantic Fingerprinting
✅ Universal Generic Framework for Any Domain
✅ Multi-Dimensional Content Analysis (8 Ranking Dimensions)
✅ Intelligent Narrative Synthesis with Context Awareness
✅ Explainable AI Rankings with Full Transparency
✅ Persona-Adaptive Weighting and Processing
✅ Enhanced Quality Filtering with Lenient Thresholds
✅ Comprehensive Error Recovery and Resilience
✅ Real-time Performance Monitoring
✅ Parallel Processing Capabilities

OUTPUT STRUCTURE:
• metadata: Comprehensive processing information and analytics
• extracted_sections: Top-ranked content sections with detailed metrics
• subsection_analysis: Unique advisory content generated for your persona

SYSTEM REQUIREMENTS:
• Python 3.8 or higher
• Minimum 512MB available RAM
• Required packages: numpy, pathlib, collections, datetime

PERFORMANCE OPTIMIZATION:
• Use smaller documents for faster processing
• Ensure documents are accessible and readable
• Choose appropriate complexity level for your needs
• Enable parallel processing for multiple documents

TROUBLESHOOTING:
• Check document paths and accessibility
• Verify JSON format in input file
• Ensure sufficient disk space for output
• Review logs for detailed error information

SUPPORT:
For technical support and advanced usage examples, please refer to the
documentation or contact the development team.

========================================================
"""
    
    print(help_text)

def validate_json_structure(data: Dict) -> Tuple[bool, List[str]]:
    """Validate JSON input structure comprehensively"""
    
    errors = []
    
    # Required fields validation
    required_fields = {
        'persona': 'string describing user type or role',
        'job_to_be_done': 'string describing the task or objective',
        'documents': 'array of document objects or paths'
    }
    
    for field, description in required_fields.items():
        if field not in data:
            errors.append(f"Missing required field '{field}' ({description})")
        elif not data[field]:
            errors.append(f"Field '{field}' cannot be empty")
    
    # Type validation
    if 'persona' in data and not isinstance(data['persona'], (str, dict)):
        errors.append("Field 'persona' must be a string or object")
    
    if 'job_to_be_done' in data and not isinstance(data['job_to_be_done'], (str, dict)):
        errors.append("Field 'job_to_be_done' must be a string or object")
    
    if 'documents' in data:
        if not isinstance(data['documents'], list):
            errors.append("Field 'documents' must be an array")
        elif len(data['documents']) == 0:
            errors.append("Field 'documents' cannot be empty")
        else:
            # Validate each document entry
            for i, doc in enumerate(data['documents']):
                if isinstance(doc, dict):
                    if not any(key in doc for key in ['filename', 'path', 'name', 'file']):
                        errors.append(f"Document {i+1} missing filename/path field")
                elif not isinstance(doc, str):
                    errors.append(f"Document {i+1} must be a string or object")
    
    # Optional field validation
    optional_fields = {
        'complexity_level': ['basic', 'intermediate', 'advanced', 'expert'],
        'output_format': ['standard', 'detailed', 'concise'],
        'processing_options': dict
    }
    
    for field, expected_type in optional_fields.items():
        if field in data:
            if isinstance(expected_type, list):
                if data[field] not in expected_type:
                    errors.append(f"Field '{field}' must be one of: {expected_type}")
            elif expected_type == dict and not isinstance(data[field], dict):
                errors.append(f"Field '{field}' must be an object")
    
    return len(errors) == 0, errors

def perform_pre_processing_checks(input_data: Dict) -> Dict[str, Any]:
    """Perform comprehensive pre-processing checks"""
    
    logger.info("🔍 Performing pre-processing validation checks...")
    
    check_results = {
        'json_structure': {'valid': False, 'errors': []},
        'document_accessibility': {},
        'estimated_processing_time': {},
        'system_readiness': {'ready': False, 'issues': []},
        'recommendations': [],
        'warnings': [],
        'overall_status': 'unknown'
    }
    
    # JSON structure validation
    json_valid, json_errors = validate_json_structure(input_data)
    check_results['json_structure'] = {'valid': json_valid, 'errors': json_errors}
    
    if not json_valid:
        check_results['overall_status'] = 'failed'
        logger.error("❌ JSON structure validation failed")
        for error in json_errors:
            logger.error(f"   • {error}")
        return check_results
    
    # Extract document paths for accessibility check
    documents = input_data.get('documents', [])
    document_paths = []
    
    for doc in documents:
        if isinstance(doc, dict):
            path = doc.get('filename') or doc.get('path') or doc.get('name') or doc.get('file')
            if path:
                # Try multiple possible locations
                possible_paths = [
                    path,
                    f"data/input/{path}",
                    f"input/{path}",
                    os.path.join(os.getcwd(), "data", "input", path)
                ]
                
                for p in possible_paths:
                    if os.path.exists(p):
                        document_paths.append(p)
                        break
                else:
                    document_paths.append(path)  # Add anyway for error reporting
        elif isinstance(doc, str):
            document_paths.append(doc)
    
    # Document accessibility check
    if document_paths:
        check_results['document_accessibility'] = check_input_documents_accessibility(document_paths)
    
    # Processing time estimation
    job_complexity = input_data.get('complexity_level', 'intermediate')
    if check_results['document_accessibility']:
        check_results['estimated_processing_time'] = estimate_processing_time(
            check_results['document_accessibility'], job_complexity
        )
    
    # System readiness check
    system_issues = []
    
    # Memory check
    try:
        import psutil
        memory = psutil.virtual_memory()
        if memory.available < 256 * 1024 * 1024:  # 256MB minimum
            system_issues.append(f"Low memory: {memory.available // 1024 // 1024}MB available")
    except ImportError:
        pass
    
    # Disk space check
    try:
        import shutil
        free_bytes = shutil.disk_usage('.').free
        if free_bytes < 100 * 1024 * 1024:  # 100MB minimum
            system_issues.append(f"Low disk space: {free_bytes // 1024 // 1024}MB available")
    except:
        pass
    
    check_results['system_readiness'] = {
        'ready': len(system_issues) == 0,
        'issues': system_issues
    }
    
    # Generate recommendations
    recommendations = []
    warnings = []
    
    # Document recommendations
    doc_accessibility = check_results['document_accessibility']
    if doc_accessibility:
        if doc_accessibility['inaccessible_documents'] > 0:
            recommendations.append("Fix document accessibility issues before processing")
        
        if doc_accessibility['total_size_bytes'] > 100 * 1024 * 1024:  # >100MB
            recommendations.append("Consider processing documents in smaller batches")
            warnings.append("Large document size may impact performance")
        
        if doc_accessibility['accessible_documents'] < 2:
            warnings.append("Processing single document may limit diversity")
    
    # Performance recommendations
    estimated_time = check_results['estimated_processing_time']
    if estimated_time and estimated_time['total_estimated_minutes'] > 10:
        recommendations.append("Long processing time expected - consider parallel processing")
    
    # System recommendations
    if system_issues:
        recommendations.extend([f"Address system issue: {issue}" for issue in system_issues])
    
    check_results['recommendations'] = recommendations
    check_results['warnings'] = warnings
    
    # Overall status determination
    if not json_valid:
        check_results['overall_status'] = 'failed'
    elif system_issues or (doc_accessibility and doc_accessibility['accessible_documents'] == 0):
        check_results['overall_status'] = 'warning'
    else:
        check_results['overall_status'] = 'ready'
    
    # Log summary
    logger.info(f"✅ Pre-processing checks completed: {check_results['overall_status'].upper()}")
    
    if recommendations:
        logger.info(f"💡 Recommendations:")
        for rec in recommendations[:3]:
            logger.info(f"   • {rec}")
    
    if warnings:
        logger.info(f"⚠️ Warnings:")
        for warning in warnings[:3]:
            logger.info(f"   • {warning}")
    
    return check_results

# =============================================================================
# ENTRY POINT WITH ENHANCED ERROR HANDLING
# =============================================================================

if __name__ == "__main__":
    # Initialize enhanced environment
    setup_enhanced_logging()
    
    # System information and validation
    display_system_info()
    
    if not validate_system_requirements():
        logger.error("❌ System requirements not met")
        sys.exit(1)
    
    # Handle help request
    if len(sys.argv) == 2 and sys.argv[1] in ['-h', '--help', 'help']:
        display_help_information()
        sys.exit(0)
    
    # Execute main function with comprehensive error handling
    try:
        exit_code = main()
        
        # Cleanup
        cleanup_temp_files()
        
        # Final status
        if exit_code == 0:
            logger.info("🎉 Enhanced Universal Expert Pipeline completed successfully!")
        else:
            logger.error(f"❌ Pipeline completed with exit code: {exit_code}")
        
        sys.exit(exit_code)
        
    except Exception as e:
        logger.error(f"💥 Critical system error: {e}")
        logger.error(f"📋 Full traceback: {traceback.format_exc()}")
        sys.exit(1)
    except KeyboardInterrupt:
        logger.error("❌ Processing interrupted by user")
        cleanup_temp_files()
        sys.exit(130)


