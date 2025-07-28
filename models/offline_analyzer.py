import logging
import re
from typing import Dict, List, Tuple, Optional, Set, Union
from collections import Counter, defaultdict
import math
from enum import Enum
import numpy as np
import json
from datetime import datetime
import hashlib
import difflib
from itertools import combinations

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# =============================================================================
# EXPANDED UNIVERSAL ENUMS AND CONFIGURATIONS
# =============================================================================

class UniversalDomain(Enum):
    """Comprehensive universal domain classification"""
    ACADEMIC_RESEARCH = "academic_research"
    EDUCATIONAL = "educational"
    BUSINESS_OPERATIONS = "business_operations"
    HR_MANAGEMENT = "hr_management"
    TECHNOLOGY_SOFTWARE = "technology_software"
    HEALTHCARE_MEDICAL = "healthcare_medical"
    LEGAL_COMPLIANCE = "legal_compliance"
    MARKETING_SALES = "marketing_sales"
    TRAVEL_HOSPITALITY = "travel_hospitality"
    NEWS_MEDIA = "news_media"
    FINANCE_BANKING = "finance_banking"
    MANUFACTURING = "manufacturing"
    CONSULTING = "consulting"
    GOVERNMENT = "government"
    NONPROFIT = "nonprofit"
    AGRICULTURE = "agriculture"
    ENERGY_UTILITIES = "energy_utilities"
    TRANSPORTATION = "transportation"
    REAL_ESTATE = "real_estate"
    ENTERTAINMENT_MEDIA = "entertainment_media"
    RETAIL_ECOMMERCE = "retail_ecommerce"
    TELECOMMUNICATIONS = "telecommunications"
    INSURANCE = "insurance"
    PHARMACEUTICALS = "pharmaceuticals"
    AEROSPACE_DEFENSE = "aerospace_defense"

class UniversalPersona(Enum):
    """Comprehensive universal persona types with 25+ personas"""
    # Original personas
    RESEARCHER = "researcher"
    STUDENT = "student"
    BUSINESS_ANALYST = "business_analyst"
    HR_PROFESSIONAL = "hr_professional"
    IT_PROFESSIONAL = "it_professional"
    MARKETING_PROFESSIONAL = "marketing_professional"
    LAWYER = "lawyer"
    DOCTOR = "doctor"
    ENGINEER = "engineer"
    TEACHER = "teacher"
    CONSULTANT = "consultant"
    TRAVEL_PLANNER = "travel_planner"
    JOURNALIST = "journalist"
    ENTREPRENEUR = "entrepreneur"
    FINANCIAL_ADVISOR = "financial_advisor"
    PROJECT_MANAGER = "project_manager"
    DATA_SCIENTIST = "data_scientist"
    PRODUCT_MANAGER = "product_manager"
    DESIGNER = "designer"
    SALES_PROFESSIONAL = "sales_professional"
    
    # 20+ New personas added
    INVESTMENT_ANALYST = "investment_analyst"
    UNDERGRADUATE_CHEMISTRY_STUDENT = "undergraduate_chemistry_student"
    GRADUATE_RESEARCH_STUDENT = "graduate_research_student"
    POSTDOCTORAL_RESEARCHER = "postdoctoral_researcher"
    CLINICAL_RESEARCHER = "clinical_researcher"
    PHARMACEUTICAL_SCIENTIST = "pharmaceutical_scientist"
    BIOTECH_ANALYST = "biotech_analyst"
    VENTURE_CAPITALIST = "venture_capitalist"
    HEDGE_FUND_MANAGER = "hedge_fund_manager"
    PORTFOLIO_MANAGER = "portfolio_manager"
    QUANTITATIVE_ANALYST = "quantitative_analyst"
    RISK_ANALYST = "risk_analyst"
    COMPLIANCE_OFFICER = "compliance_officer"
    AUDIT_SPECIALIST = "audit_specialist"
    TAX_CONSULTANT = "tax_consultant"
    MANAGEMENT_CONSULTANT = "management_consultant"
    STRATEGY_CONSULTANT = "strategy_consultant"
    OPERATIONS_MANAGER = "operations_manager"
    SUPPLY_CHAIN_ANALYST = "supply_chain_analyst"
    QUALITY_ASSURANCE_SPECIALIST = "quality_assurance_specialist"
    REGULATORY_AFFAIRS_SPECIALIST = "regulatory_affairs_specialist"
    PATENT_ATTORNEY = "patent_attorney"
    INTELLECTUAL_PROPERTY_ANALYST = "intellectual_property_analyst"
    MARKET_RESEARCHER = "market_researcher"
    COMPETITIVE_INTELLIGENCE_ANALYST = "competitive_intelligence_analyst"
    ACADEMIC_ADVISOR = "academic_advisor"
    CURRICULUM_DEVELOPER = "curriculum_developer"
    INSTRUCTIONAL_DESIGNER = "instructional_designer"
    TECHNICAL_WRITER = "technical_writer"
    SCIENCE_COMMUNICATOR = "science_communicator"

class JobComplexity(Enum):
    """Job complexity levels"""
    BASIC = "basic"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"
    EXPERT = "expert"
    SPECIALIZED = "specialized"

class ContentPriority(Enum):
    """Content priority levels"""
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    OPTIONAL = "optional"

# =============================================================================
# ADVANCED ANTI-REPETITION ENGINE WITH ENHANCED ALGORITHMS
# =============================================================================

class AdvancedAntiRepetitionEngine:
    """Advanced engine to prevent repetition across generated subsections with enhanced algorithms"""
    
    def __init__(self):
        self.generated_content_tracker = {}
        self.semantic_fingerprints = set()
        self.used_openings = set()
        self.used_themes = set()
        self.content_variations = defaultdict(list)
        self.phrase_registry = set()
        self.concept_clusters = defaultdict(set)
        
        # More lenient similarity thresholds for better diversity
        self.similarity_thresholds = {
            'semantic_similarity': 0.8,      # Increased from 0.7
            'lexical_similarity': 0.75,      # Increased from 0.6
            'structural_similarity': 0.85,   # Increased from 0.8
            'opening_similarity': 0.9,       # Same
            'phrase_similarity': 0.8         # New threshold
        }
        
        # Enhanced variation strategies
        self.variation_strategies = {
            'perspective_shift': self._apply_perspective_shift,
            'focus_refinement': self._apply_focus_refinement,
            'detail_level_adjustment': self._apply_detail_adjustment,
            'contextual_reframing': self._apply_contextual_reframing,
            'methodological_variation': self._apply_methodological_variation,
            'audience_adaptation': self._apply_audience_adaptation,
            'temporal_framing': self._apply_temporal_framing,
            'scope_adjustment': self._apply_scope_adjustment,
            'analytical_perspective': self._apply_analytical_perspective,
            'practical_orientation': self._apply_practical_orientation
        }
        
        logger.info("🔄 Advanced Anti-Repetition Engine initialized with enhanced algorithms")
    
    def validate_uniqueness(self, new_content: str, subsection_index: int, 
                          context: Dict, job_requirements: Dict) -> Dict:
        """Enhanced uniqueness validation with more sophisticated analysis"""
        
        if not new_content or len(new_content.strip()) < 20:
            return {'is_unique': False, 'reason': 'content_too_short', 'suggestions': []}
        
        # Generate enhanced content fingerprint
        fingerprint = self._generate_enhanced_content_fingerprint(new_content)
        
        # Comprehensive similarity analysis
        similarity_analysis = self._analyze_comprehensive_similarity(new_content, fingerprint)
        
        # More nuanced uniqueness determination
        is_unique = self._determine_enhanced_uniqueness(similarity_analysis)
        
        # Generate intelligent variations if needed
        variations = []
        if not is_unique:
            variations = self._generate_intelligent_variations(
                new_content, similarity_analysis, context, job_requirements
            )
        
        # Track with enhanced metadata
        self._track_enhanced_content(new_content, fingerprint, subsection_index, context)
        
        return {
            'is_unique': is_unique,
            'similarity_analysis': similarity_analysis,
            'variations': variations,
            'fingerprint': fingerprint,
            'uniqueness_score': self._calculate_enhanced_uniqueness_score(similarity_analysis),
            'diversity_metrics': self._calculate_diversity_metrics(new_content),
            'recommendation': self._generate_uniqueness_recommendation(similarity_analysis, is_unique)
        }
    
    def _generate_enhanced_content_fingerprint(self, content: str) -> str:
        """Generate enhanced semantic fingerprint with multiple dimensions"""
        
        # Extract semantic elements with enhanced processing
        words = re.findall(r'\b[a-zA-Z]{3,}\b', content.lower())
        
        # Enhanced stop words list
        stop_words = {
            'the', 'and', 'for', 'with', 'this', 'that', 'from', 'they', 'have', 'will',
            'are', 'was', 'were', 'been', 'being', 'had', 'has', 'can', 'could', 'should',
            'would', 'may', 'might', 'must', 'shall', 'into', 'onto', 'upon', 'over',
            'under', 'above', 'below', 'through', 'across', 'between', 'among', 'within'
        }
        meaningful_words = [w for w in words if w not in stop_words]
        
        # Create enhanced semantic signature
        word_freq = Counter(meaningful_words)
        top_words = [word for word, freq in word_freq.most_common(15)]  # Increased from 10
        
        # Extract key phrases (2-3 word combinations)
        phrases = []
        for i in range(len(meaningful_words) - 1):
            if len(meaningful_words) > i + 1:
                phrase = f"{meaningful_words[i]} {meaningful_words[i+1]}"
                if len(phrase) > 8:  # Only meaningful phrases
                    phrases.append(phrase)
        
        # Extract structural elements with enhancement
        sentences = re.split(r'[.!?]+', content)
        sentence_lengths = [len(s.split()) for s in sentences if s.strip()]
        avg_sentence_length = np.mean(sentence_lengths) if sentence_lengths else 0
        
        # Extract domain-specific terms
        technical_terms = re.findall(r'\b[a-zA-Z]{8,}\b', content)
        proper_nouns = re.findall(r'\b[A-Z][a-zA-Z]*\b', content)
        
        # Create comprehensive fingerprint
        fingerprint_data = {
            'top_words': sorted(top_words),
            'key_phrases': sorted(phrases[:10]),
            'technical_terms': sorted(technical_terms[:5]),
            'proper_nouns': sorted(proper_nouns[:5]),
            'word_count': len(meaningful_words),
            'sentence_count': len(sentences),
            'avg_sentence_length': avg_sentence_length,
            'content_hash': hashlib.md5(content.encode()).hexdigest()[:12],
            'structure_pattern': self._extract_structure_pattern(content),
            'semantic_density': len(set(meaningful_words)) / len(meaningful_words) if meaningful_words else 0
        }
        
        return json.dumps(fingerprint_data, sort_keys=True)
    
    def _extract_structure_pattern(self, content: str) -> str:
        """Extract structural pattern of content"""
        patterns = []
        
        # Check for common academic patterns
        if re.search(r'\b(first|second|third|finally)\b', content.lower()):
            patterns.append('sequential')
        if re.search(r'\b(however|therefore|consequently)\b', content.lower()):
            patterns.append('logical')
        if re.search(r'\b(for example|such as|including)\b', content.lower()):
            patterns.append('exemplified')
        if re.search(r'\b(methodology|approach|method)\b', content.lower()):
            patterns.append('methodological')
        if re.search(r'\b(results|findings|conclusion)\b', content.lower()):
            patterns.append('empirical')
        
        return '_'.join(sorted(patterns)) if patterns else 'general'
    
    def _analyze_comprehensive_similarity(self, new_content: str, fingerprint: str) -> Dict:
        """Enhanced comprehensive similarity analysis"""
        
        analysis = {
            'semantic_similarity': 0.0,
            'lexical_similarity': 0.0,
            'structural_similarity': 0.0,
            'opening_similarity': 0.0,
            'phrase_similarity': 0.0,
            'concept_similarity': 0.0,
            'similar_content_indices': [],
            'similarity_breakdown': {}
        }
        
        new_words = set(re.findall(r'\b[a-zA-Z]{3,}\b', new_content.lower()))
        new_opening = new_content[:150].lower()  # Increased from 100
        new_phrases = self._extract_key_phrases(new_content)
        new_concepts = self._extract_concepts(new_content)
        
        # Compare with existing content
        for index, tracked_content in self.generated_content_tracker.items():
            existing_content = tracked_content['content']
            existing_words = set(re.findall(r'\b[a-zA-Z]{3,}\b', existing_content.lower()))
            existing_opening = existing_content[:150].lower()
            existing_phrases = self._extract_key_phrases(existing_content)
            existing_concepts = self._extract_concepts(existing_content)
            
            # Enhanced semantic similarity (Jaccard + weighted terms)
            if new_words and existing_words:
                intersection = new_words.intersection(existing_words)
                union = new_words.union(existing_words)
                base_semantic_sim = len(intersection) / len(union)
                
                # Weight by term importance
                important_intersection = [w for w in intersection if len(w) > 6]
                weighted_semantic_sim = base_semantic_sim + (len(important_intersection) * 0.1)
                
                analysis['semantic_similarity'] = max(analysis['semantic_similarity'], 
                                                    min(weighted_semantic_sim, 1.0))
            
            # Enhanced lexical similarity with multiple algorithms
            lexical_sim_difflib = difflib.SequenceMatcher(None, new_content, existing_content).ratio()
            lexical_sim_words = len(new_words.intersection(existing_words)) / len(new_words.union(existing_words)) if (new_words or existing_words) else 0
            lexical_sim_combined = (lexical_sim_difflib + lexical_sim_words) / 2
            
            analysis['lexical_similarity'] = max(analysis['lexical_similarity'], lexical_sim_combined)
            
            # Enhanced opening similarity with context awareness
            opening_sim = difflib.SequenceMatcher(None, new_opening, existing_opening).ratio()
            # Boost similarity if openings have same structure
            if self._have_similar_opening_structure(new_opening, existing_opening):
                opening_sim += 0.1
            analysis['opening_similarity'] = max(analysis['opening_similarity'], min(opening_sim, 1.0))
            
            # Phrase-level similarity
            if new_phrases and existing_phrases:
                phrase_intersection = new_phrases.intersection(existing_phrases)
                phrase_union = new_phrases.union(existing_phrases)
                phrase_sim = len(phrase_intersection) / len(phrase_union)
                analysis['phrase_similarity'] = max(analysis['phrase_similarity'], phrase_sim)
            
            # Concept-level similarity
            if new_concepts and existing_concepts:
                concept_intersection = new_concepts.intersection(existing_concepts)
                concept_union = new_concepts.union(existing_concepts)
                concept_sim = len(concept_intersection) / len(concept_union)
                analysis['concept_similarity'] = max(analysis['concept_similarity'], concept_sim)
            
            # Track similar content with detailed breakdown
            overall_similarity = (analysis['semantic_similarity'] + analysis['lexical_similarity'] + 
                                analysis['opening_similarity'] + analysis['phrase_similarity']) / 4
            
            if overall_similarity > 0.4:  # Lower threshold for tracking
                analysis['similar_content_indices'].append({
                    'index': index,
                    'overall_similarity': overall_similarity,
                    'semantic': analysis['semantic_similarity'],
                    'lexical': analysis['lexical_similarity'],
                    'opening': analysis['opening_similarity'],
                    'phrase': analysis['phrase_similarity']
                })
        
        # Enhanced fingerprint similarity analysis
        if fingerprint in self.semantic_fingerprints:
            analysis['structural_similarity'] = 1.0
        else:
            max_structural_sim = 0.0
            for existing_fp in self.semantic_fingerprints:
                try:
                    existing_data = json.loads(existing_fp)
                    new_data = json.loads(fingerprint)
                    structural_sim = self._calculate_fingerprint_similarity(new_data, existing_data)
                    max_structural_sim = max(max_structural_sim, structural_sim)
                except (json.JSONDecodeError, KeyError):
                    continue
            analysis['structural_similarity'] = max_structural_sim
        
        return analysis
    
    def _extract_key_phrases(self, content: str) -> Set[str]:
        """Extract key phrases with enhanced algorithms"""
        phrases = set()
        
        # Clean content
        words = re.findall(r'\b[a-zA-Z]{3,}\b', content.lower())
        
        # Extract 2-3 word meaningful phrases
        for i in range(len(words) - 1):
            if i + 1 < len(words):
                phrase2 = f"{words[i]} {words[i+1]}"
                if len(phrase2) > 8 and not any(stop in phrase2 for stop in ['the ', 'and ', 'for ', 'with ']):
                    phrases.add(phrase2)
            
            if i + 2 < len(words):
                phrase3 = f"{words[i]} {words[i+1]} {words[i+2]}"
                if len(phrase3) > 12 and not any(stop in phrase3 for stop in ['the ', 'and ', 'for ', 'with ']):
                    phrases.add(phrase3)
        
        # Extract noun phrases
        noun_phrases = re.findall(r'\b(?:[A-Z][a-z]+\s+)*[A-Z][a-z]+\b', content)
        phrases.update([np.lower() for np in noun_phrases if len(np) > 6])
        
        return phrases
    
    def _extract_concepts(self, content: str) -> Set[str]:
        """Extract domain concepts with enhanced recognition"""
        concepts = set()
        
        # Academic/research concepts
        academic_patterns = [
            r'\b(?:methodology|approach|framework|model|theory|analysis|evaluation|assessment)\b',
            r'\b(?:literature|research|study|investigation|findings|results|conclusion)\b',
            r'\b(?:performance|benchmark|metric|criterion|standard|measure)\b',
            r'\b(?:dataset|data|algorithm|method|technique|procedure|protocol)\b'
        ]
        
        for pattern in academic_patterns:
            matches = re.findall(pattern, content.lower())
            concepts.update(matches)
        
        # Domain-specific terms (longer words likely to be technical)
        technical_terms = re.findall(r'\b[a-zA-Z]{8,}\b', content.lower())
        concepts.update(technical_terms[:10])  # Top 10 technical terms
        
        return concepts
    
    def _have_similar_opening_structure(self, opening1: str, opening2: str) -> bool:
        """Check if two openings have similar structure"""
        
        # Common opening patterns
        patterns = [
            r'^(?:for|to)\s+(?:effective|comprehensive|systematic)',
            r'^understanding\s+\w+\s+requires',
            r'^(?:developing|building|creating)\s+\w+\s+involves',
            r'^(?:analyzing|evaluating|assessing)\s+\w+\s+requires'
        ]
        
        for pattern in patterns:
            if re.search(pattern, opening1) and re.search(pattern, opening2):
                return True
        
        return False
    
    def _calculate_fingerprint_similarity(self, fp1: Dict, fp2: Dict) -> float:
        """Calculate similarity between two fingerprints"""
        
        similarity_score = 0.0
        
        # Top words similarity
        words1 = set(fp1.get('top_words', []))
        words2 = set(fp2.get('top_words', []))
        if words1 and words2:
            words_sim = len(words1.intersection(words2)) / len(words1.union(words2))
            similarity_score += words_sim * 0.3
        
        # Key phrases similarity
        phrases1 = set(fp1.get('key_phrases', []))
        phrases2 = set(fp2.get('key_phrases', []))
        if phrases1 and phrases2:
            phrases_sim = len(phrases1.intersection(phrases2)) / len(phrases1.union(phrases2))
            similarity_score += phrases_sim * 0.3
        
        # Technical terms similarity
        tech1 = set(fp1.get('technical_terms', []))
        tech2 = set(fp2.get('technical_terms', []))
        if tech1 and tech2:
            tech_sim = len(tech1.intersection(tech2)) / len(tech1.union(tech2))
            similarity_score += tech_sim * 0.2
        
        # Structure pattern similarity
        struct1 = fp1.get('structure_pattern', '')
        struct2 = fp2.get('structure_pattern', '')
        if struct1 == struct2 and struct1 != 'general':
            similarity_score += 0.2
        
        return min(similarity_score, 1.0)
    
    def _determine_enhanced_uniqueness(self, similarity_analysis: Dict) -> bool:
        """Enhanced uniqueness determination with more nuanced logic"""
        
        # Multi-factor uniqueness assessment
        factors = []
        
        # Semantic uniqueness
        if similarity_analysis['semantic_similarity'] <= self.similarity_thresholds['semantic_similarity']:
            factors.append('semantic_unique')
        
        # Lexical uniqueness
        if similarity_analysis['lexical_similarity'] <= self.similarity_thresholds['lexical_similarity']:
            factors.append('lexical_unique')
        
        # Structural uniqueness
        if similarity_analysis['structural_similarity'] <= self.similarity_thresholds['structural_similarity']:
            factors.append('structural_unique')
        
        # Opening uniqueness
        if similarity_analysis['opening_similarity'] <= self.similarity_thresholds['opening_similarity']:
            factors.append('opening_unique')
        
        # Phrase uniqueness
        if similarity_analysis['phrase_similarity'] <= self.similarity_thresholds['phrase_similarity']:
            factors.append('phrase_unique')
        
        # Require at least 3 out of 5 factors to be unique
        return len(factors) >= 3
    
    def _generate_intelligent_variations(self, content: str, similarity_analysis: Dict,
                                       context: Dict, job_requirements: Dict) -> List[str]:
        """Generate intelligent variations with enhanced strategies"""
        
        variations = []
        
        # Determine which strategies to apply based on similarity analysis
        strategies_to_apply = []
        
        if similarity_analysis['opening_similarity'] > 0.7:
            strategies_to_apply.extend(['perspective_shift', 'audience_adaptation'])
        
        if similarity_analysis['semantic_similarity'] > 0.6:
            strategies_to_apply.extend(['focus_refinement', 'scope_adjustment'])
        
        if similarity_analysis['structural_similarity'] > 0.7:
            strategies_to_apply.extend(['detail_level_adjustment', 'temporal_framing'])
        
        if similarity_analysis['lexical_similarity'] > 0.6:
            strategies_to_apply.extend(['contextual_reframing', 'analytical_perspective'])
        
        if similarity_analysis['phrase_similarity'] > 0.6:
            strategies_to_apply.extend(['methodological_variation', 'practical_orientation'])
        
        # Always include some base strategies
        if not strategies_to_apply:
            strategies_to_apply = ['perspective_shift', 'focus_refinement', 'practical_orientation']
        
        # Apply strategies with error handling
        for strategy in set(strategies_to_apply):  # Remove duplicates
            if strategy in self.variation_strategies:
                try:
                    variation = self.variation_strategies[strategy](
                        content, context, job_requirements
                    )
                    if variation and variation != content and len(variation) > 50:
                        variations.append(variation)
                except Exception as e:
                    logger.warning(f"Variation strategy {strategy} failed: {e}")
        
        return variations[:5]  # Return top 5 variations
    
    def _calculate_enhanced_uniqueness_score(self, similarity_analysis: Dict) -> float:
        """Calculate enhanced uniqueness score with weighted factors"""
        
        # Weighted penalty calculation
        semantic_penalty = similarity_analysis['semantic_similarity'] * 0.25
        lexical_penalty = similarity_analysis['lexical_similarity'] * 0.20
        structural_penalty = similarity_analysis['structural_similarity'] * 0.20
        opening_penalty = similarity_analysis['opening_similarity'] * 0.15
        phrase_penalty = similarity_analysis['phrase_similarity'] * 0.15
        concept_penalty = similarity_analysis['concept_similarity'] * 0.05
        
        total_penalty = (semantic_penalty + lexical_penalty + structural_penalty + 
                        opening_penalty + phrase_penalty + concept_penalty)
        
        uniqueness_score = max(0.0, 1.0 - total_penalty)
        
        return uniqueness_score
    
    def _calculate_diversity_metrics(self, content: str) -> Dict:
        """Calculate diversity metrics for content"""
        
        words = re.findall(r'\b[a-zA-Z]{3,}\b', content.lower())
        
        return {
            'lexical_diversity': len(set(words)) / len(words) if words else 0,
            'sentence_variety': len(set([len(s.split()) for s in re.split(r'[.!?]+', content) if s.strip()])),
            'technical_density': len([w for w in words if len(w) > 7]) / len(words) if words else 0,
            'structural_complexity': len(re.findall(r'[,;:]', content)) / len(content) if content else 0
        }
    
    def _generate_uniqueness_recommendation(self, similarity_analysis: Dict, is_unique: bool) -> str:
        """Generate recommendation for improving uniqueness"""
        
        if is_unique:
            return "Content is sufficiently unique across all dimensions."
        
        recommendations = []
        
        if similarity_analysis['semantic_similarity'] > 0.6:
            recommendations.append("Consider using different terminology and concepts")
        
        if similarity_analysis['opening_similarity'] > 0.8:
            recommendations.append("Vary the opening structure and framing")
        
        if similarity_analysis['phrase_similarity'] > 0.6:
            recommendations.append("Use alternative phrasing and expressions")
        
        if similarity_analysis['structural_similarity'] > 0.7:
            recommendations.append("Modify the organizational structure")
        
        if not recommendations:
            recommendations.append("Apply general content variation techniques")
        
        return "Recommendations: " + "; ".join(recommendations)
    
    # Enhanced variation strategy implementations
    def _apply_audience_adaptation(self, content: str, context: Dict, job_requirements: Dict) -> str:
        """Apply audience-specific adaptation"""
        
        audience_frames = {
            'researchers': "For comprehensive academic investigation",
            'students': "For effective learning and understanding",
            'professionals': "For practical professional application",
            'analysts': "For thorough analytical evaluation",
            'managers': "For strategic implementation and oversight"
        }
        
        # Determine target audience from context
        target_audience = context.get('target_audience', 'professionals')
        
        if ':' in content:
            _, main_content = content.split(':', 1)
        else:
            main_content = content
        
        frame = audience_frames.get(target_audience, "For effective implementation")
        return f"{frame}:{main_content}"
    
    def _apply_temporal_framing(self, content: str, context: Dict, job_requirements: Dict) -> str:
        """Apply temporal framing variation"""
        
        temporal_frames = [
            "For immediate implementation",
            "For long-term strategic development",
            "For current operational needs",
            "For future-oriented planning",
            "For progressive advancement"
        ]
        
        subsection_index = context.get('position', 0)
        frame = temporal_frames[subsection_index % len(temporal_frames)]
        
        if ':' in content:
            _, main_content = content.split(':', 1)
        else:
            main_content = content
        
        return f"{frame}:{main_content}"
    
    def _apply_scope_adjustment(self, content: str, context: Dict, job_requirements: Dict) -> str:
        """Apply scope adjustment variation"""
        
        scope_frames = [
            "For comprehensive coverage",
            "For focused application",
            "For broad understanding",
            "For specific implementation",
            "For integrated approach"
        ]
        
        subsection_index = context.get('position', 0)
        frame = scope_frames[subsection_index % len(scope_frames)]
        
        if ':' in content:
            _, main_content = content.split(':', 1)
        else:
            main_content = content
        
        return f"{frame}:{main_content}"
    
    def _apply_analytical_perspective(self, content: str, context: Dict, job_requirements: Dict) -> str:
        """Apply analytical perspective variation"""
        
        analytical_frames = [
            "From an analytical standpoint",
            "Through systematic evaluation",
            "Via comprehensive assessment",
            "Using structured analysis",
            "Through methodical examination"
        ]
        
        subsection_index = context.get('position', 0)
        frame = analytical_frames[subsection_index % len(analytical_frames)]
        
        if ':' in content:
            _, main_content = content.split(':', 1)
        else:
            main_content = content
        
        return f"{frame}:{main_content}"
    
    def _apply_practical_orientation(self, content: str, context: Dict, job_requirements: Dict) -> str:
        """Apply practical orientation variation"""
        
        practical_frames = [
            "For practical implementation",
            "With applied focus",
            "Through hands-on approach",
            "For real-world application",
            "Via practical methodology"
        ]
        
        subsection_index = context.get('position', 0)
        frame = practical_frames[subsection_index % len(practical_frames)]
        
        if ':' in content:
            _, main_content = content.split(':', 1)
        else:
            main_content = content
        
        return f"{frame}:{main_content}"
    
    # Existing variation methods with enhancements
    def _apply_perspective_shift(self, content: str, context: Dict, job_requirements: Dict) -> str:
        """Enhanced perspective shift to content"""
        
        if ':' in content:
            opening, main_content = content.split(':', 1)
        else:
            opening = "For your objectives"
            main_content = content
        
        # Enhanced perspective openings
        perspective_openings = [
            "For operational implementation",
            "To optimize your approach",
            "For strategic advancement",
            "To enhance your methodology",
            "For comprehensive results",
            "To maximize effectiveness",
            "For optimal outcomes",
            "To systematically address",
            "For methodical progression",
            "To ensure comprehensive coverage"
        ]
        
        # Select unused opening or cycle through
        subsection_index = context.get('position', 0)
        for i, alt_opening in enumerate(perspective_openings):
            candidate_opening = perspective_openings[(subsection_index + i) % len(perspective_openings)]
            if candidate_opening not in self.used_openings:
                self.used_openings.add(candidate_opening)
                return f"{candidate_opening}:{main_content}"
        
        # Fallback with modification
        return f"To systematically approach{main_content}"
    
    def _apply_focus_refinement(self, content: str, context: Dict, job_requirements: Dict) -> str:
        """Enhanced focus refinement to content"""
        
        key_themes = job_requirements.get('key_themes', [])
        success_keywords = job_requirements.get('success_keywords', [])
        
        content_lower = content.lower()
        theme_emphasis = {}
        
        # Analyze theme emphasis with better scoring
        for theme in key_themes + success_keywords:
            if theme and theme.lower() in content_lower:
                # Count occurrences and weight by theme importance
                occurrences = content_lower.count(theme.lower())
                importance_weight = len(theme) / 10.0  # Longer themes are potentially more important
                theme_emphasis[theme] = occurrences * importance_weight
        
        # Select least or most emphasized theme based on position
        if theme_emphasis:
            subsection_index = context.get('position', 0)
            
            if subsection_index % 2 == 0:
                # Even positions: focus on least emphasized
                selected_theme = min(theme_emphasis.keys(), key=lambda x: theme_emphasis[x])
                opening_template = "To focus specifically on {}"
            else:
                # Odd positions: focus on most emphasized
                selected_theme = max(theme_emphasis.keys(), key=lambda x: theme_emphasis[x])
                opening_template = "To comprehensively address {}"
            
            if ':' in content:
                _, main_content = content.split(':', 1)
            else:
                main_content = content
            
            new_opening = opening_template.format(selected_theme)
            return f"{new_opening}:{main_content}"
        
        return content
    
    def _apply_detail_adjustment(self, content: str, context: Dict, job_requirements: Dict) -> str:
        """Enhanced detail level adjustment"""
        
        sentences = [s.strip() for s in re.split(r'[.!?]+', content) if s.strip()]
        
        if not sentences or len(sentences) <= 2:
            return content
        
        subsection_index = context.get('position', 0)
        
        # More sophisticated sentence selection
        if subsection_index % 3 == 0:
            # High-level overview (shorter, broader sentences)
            selected_sentences = [s for s in sentences if len(s.split()) <= 20]
            opening_modifier = "For strategic overview"
        elif subsection_index % 3 == 1:
            # Detailed focus (longer, specific sentences)
            selected_sentences = [s for s in sentences if len(s.split()) > 12]
            opening_modifier = "For detailed implementation"
        else:
            # Balanced approach (medium length sentences)
            selected_sentences = [s for s in sentences if 8 <= len(s.split()) <= 18]
            opening_modifier = "For balanced approach"
        
        if selected_sentences:
            # Determine if original had opening
            if ':' in content and ':' in sentences[0]:
                main_content = '. '.join(selected_sentences[1:])
                return f"{opening_modifier}: {main_content}."
            else:
                main_content = '. '.join(selected_sentences)
                return f"{opening_modifier}: {main_content}."
        
        return content
    
    def _apply_contextual_reframing(self, content: str, context: Dict, job_requirements: Dict) -> str:
        """Enhanced contextual reframing"""
        
        if ':' in content:
            opening, main_content = content.split(':', 1)
        else:
            opening = ""
            main_content = content
        
        subsection_index = context.get('position', 0)
        
        # Enhanced contextual frames with more variety
        contextual_frames = [
            "For practical application",
            "For strategic implementation",
            "For operational excellence",
            "For systematic approach",
            "For comprehensive coverage",
            "For effective execution",
            "For optimal performance",
            "For structured methodology",
            "For integrated solution",
            "For sustainable implementation"
        ]
        
        frame_index = subsection_index % len(contextual_frames)
        new_opening = contextual_frames[frame_index]
        
        return f"{new_opening}:{main_content}"
    
    def _apply_methodological_variation(self, content: str, context: Dict, job_requirements: Dict) -> str:
        """Enhanced methodological variation"""
        
        action_verbs = job_requirements.get('action_verbs', ['implement'])
        target_objects = job_requirements.get('target_objects', ['solutions'])
        
        subsection_index = context.get('position', 0)
        
        # Enhanced methodological approaches
        methodological_approaches = [
            f"To systematically {action_verbs[0] if action_verbs else 'implement'}",
            f"For structured {action_verbs[0] if action_verbs else 'implementation'} of",
            f"To comprehensively address {target_objects[0] if target_objects else 'requirements'}",
            f"For methodical {action_verbs[0] if action_verbs else 'approach'} to",
            f"Through systematic {action_verbs[0] if action_verbs else 'development'} of",
            f"Via structured {action_verbs[0] if action_verbs else 'methodology'} for",
            f"For comprehensive {action_verbs[0] if action_verbs else 'framework'} to",
            f"Through integrated {action_verbs[0] if action_verbs else 'approach'} to"
        ]
        
        approach_index = subsection_index % len(methodological_approaches)
        new_opening = methodological_approaches[approach_index]
        
        # Extract main content
        if ':' in content:
            _, main_content = content.split(':', 1)
        else:
            main_content = content
        
        return f"{new_opening}:{main_content}"
    
    def _track_enhanced_content(self, content: str, fingerprint: str, 
                              index: int, context: Dict):
        """Enhanced content tracking with metadata"""
        
        self.generated_content_tracker[index] = {
            'content': content,
            'fingerprint': fingerprint,
            'context': context,
            'timestamp': datetime.now().isoformat(),
            'word_count': len(content.split()),
            'character_count': len(content),
            'opening_pattern': content.split(':')[0] if ':' in content else None,
            'content_type': context.get('content_type', 'general'),
            'persona': context.get('persona', 'unknown')
        }
        
        self.semantic_fingerprints.add(fingerprint)
        
        # Track opening patterns
        if ':' in content:
            opening = content.split(':', 1)[0]
            self.used_openings.add(opening)
        
        # Track key phrases
        phrases = self._extract_key_phrases(content)
        self.phrase_registry.update(phrases)
        
        # Track concepts
        concepts = self._extract_concepts(content)
        persona = context.get('persona', 'general')
        self.concept_clusters[persona].update(concepts)
    
    def get_generation_statistics(self) -> Dict:
        """Enhanced generation statistics"""
        
        # Calculate advanced metrics
        total_generated = len(self.generated_content_tracker)
        
        # Content length statistics
        word_counts = [item['word_count'] for item in self.generated_content_tracker.values()]
        avg_word_count = np.mean(word_counts) if word_counts else 0
        
        # Opening pattern diversity
        opening_patterns = set()
        for item in self.generated_content_tracker.values():
            if item.get('opening_pattern'):
                opening_patterns.add(item['opening_pattern'])
        
        # Content type distribution
        content_types = Counter(item.get('content_type', 'general') 
                              for item in self.generated_content_tracker.values())
        
        return {
            'total_generated': total_generated,
            'unique_fingerprints': len(self.semantic_fingerprints),
            'used_openings': len(self.used_openings),
            'variation_strategies_available': len(self.variation_strategies),
            'phrase_registry_size': len(self.phrase_registry),
            'concept_clusters': len(self.concept_clusters),
            'average_word_count': round(avg_word_count, 1),
            'opening_pattern_diversity': len(opening_patterns),
            'content_type_distribution': dict(content_types),
            'diversity_score': len(self.used_openings) / max(total_generated, 1) if total_generated > 0 else 0
        }
    
    def reset_session(self):
        """Enhanced session reset"""
        
        self.generated_content_tracker.clear()
        self.semantic_fingerprints.clear()
        self.used_openings.clear()
        self.used_themes.clear()
        self.content_variations.clear()
        self.phrase_registry.clear()
        self.concept_clusters.clear()
        
        logger.info("🔄 Anti-repetition engine session reset completed")

# =============================================================================
# EXPANDED UNIVERSAL GENERIC FRAMEWORK
# =============================================================================

class UniversalGenericFramework:
    """Expanded universal framework for handling 30+ persona types and complex job scenarios"""
    
    def __init__(self):
        # Comprehensive persona characteristics for 30+ personas
        self.persona_characteristics = {
            # Original personas with enhanced characteristics
            UniversalPersona.HR_PROFESSIONAL: {
                'primary_focus': ['employee management', 'compliance', 'processes', 'talent acquisition'],
                'secondary_focus': ['policies', 'onboarding', 'benefits', 'performance management'],
                'preferred_content': ['procedural', 'regulatory', 'structured', 'policy-based'],
                'complexity_preference': 'intermediate',
                'action_orientation': 'process-driven',
                'decision_style': 'policy-based',
                'communication_style': 'formal',
                'domain_expertise': ['hr_management', 'business_operations'],
                'content_length_preference': 'medium',
                'detail_level': 'comprehensive'
            },
            
            UniversalPersona.BUSINESS_ANALYST: {
                'primary_focus': ['data analysis', 'insights', 'strategy', 'performance metrics'],
                'secondary_focus': ['metrics', 'reporting', 'optimization', 'forecasting'],
                'preferred_content': ['analytical', 'quantitative', 'strategic', 'data-driven'],
                'complexity_preference': 'advanced',
                'action_orientation': 'data-driven',
                'decision_style': 'evidence-based',
                'communication_style': 'analytical',
                'domain_expertise': ['business_operations', 'finance_banking'],
                'content_length_preference': 'long',
                'detail_level': 'detailed'
            },
            
            UniversalPersona.STUDENT: {
                'primary_focus': ['learning', 'understanding', 'practice', 'skill development'],
                'secondary_focus': ['concepts', 'examples', 'exercises', 'fundamentals'],
                'preferred_content': ['educational', 'step-by-step', 'conceptual', 'explanatory'],
                'complexity_preference': 'basic',
                'action_orientation': 'learning-focused',
                'decision_style': 'guided',
                'communication_style': 'educational',
                'domain_expertise': ['educational'],
                'content_length_preference': 'medium',
                'detail_level': 'explanatory'
            },
            
            UniversalPersona.RESEARCHER: {
                'primary_focus': ['methodology', 'analysis', 'evidence', 'investigation'],
                'secondary_focus': ['literature', 'validation', 'findings', 'theory'],
                'preferred_content': ['methodological', 'evidence-based', 'comprehensive', 'rigorous'],
                'complexity_preference': 'expert',
                'action_orientation': 'inquiry-driven',
                'decision_style': 'evidence-based',
                'communication_style': 'scholarly',
                'domain_expertise': ['academic_research'],
                'content_length_preference': 'long',
                'detail_level': 'comprehensive'
            },
            
            UniversalPersona.IT_PROFESSIONAL: {
                'primary_focus': ['implementation', 'systems', 'technology', 'development'],
                'secondary_focus': ['architecture', 'development', 'maintenance', 'security'],
                'preferred_content': ['technical', 'procedural', 'systematic', 'practical'],
                'complexity_preference': 'advanced',
                'action_orientation': 'solution-focused',
                'decision_style': 'technical',
                'communication_style': 'technical',
                'domain_expertise': ['technology_software'],
                'content_length_preference': 'long',
                'detail_level': 'technical'
            },
            
            # New personas with comprehensive characteristics
            UniversalPersona.INVESTMENT_ANALYST: {
                'primary_focus': ['financial analysis', 'market research', 'valuation', 'risk assessment'],
                'secondary_focus': ['portfolio analysis', 'sector analysis', 'company research', 'economic trends'],
                'preferred_content': ['analytical', 'quantitative', 'evidence-based', 'market-focused'],
                'complexity_preference': 'advanced',
                'action_orientation': 'data-driven',
                'decision_style': 'analytical',
                'communication_style': 'professional',
                'domain_expertise': ['finance_banking', 'business_operations'],
                'content_length_preference': 'long',
                'detail_level': 'comprehensive'
            },
            
            UniversalPersona.UNDERGRADUATE_CHEMISTRY_STUDENT: {
                'primary_focus': ['chemical concepts', 'laboratory techniques', 'problem solving', 'theory application'],
                'secondary_focus': ['molecular structure', 'reactions', 'calculations', 'experiments'],
                'preferred_content': ['educational', 'step-by-step', 'example-rich', 'conceptual'],
                'complexity_preference': 'intermediate',
                'action_orientation': 'learning-focused',
                'decision_style': 'guided',
                'communication_style': 'educational',
                'domain_expertise': ['educational', 'academic_research'],
                'content_length_preference': 'medium',
                'detail_level': 'explanatory'
            },
            
            UniversalPersona.GRADUATE_RESEARCH_STUDENT: {
                'primary_focus': ['research methodology', 'literature review', 'data analysis', 'thesis development'],
                'secondary_focus': ['experimental design', 'statistical analysis', 'academic writing', 'critical thinking'],
                'preferred_content': ['methodological', 'comprehensive', 'evidence-based', 'structured'],
                'complexity_preference': 'advanced',
                'action_orientation': 'research-focused',
                'decision_style': 'evidence-based',
                'communication_style': 'academic',
                'domain_expertise': ['academic_research', 'educational'],
                'content_length_preference': 'long',
                'detail_level': 'comprehensive'
            },
            
            UniversalPersona.POSTDOCTORAL_RESEARCHER: {
                'primary_focus': ['advanced research', 'methodology development', 'publication', 'grant writing'],
                'secondary_focus': ['collaboration', 'mentoring', 'innovation', 'career development'],
                'preferred_content': ['cutting-edge', 'methodological', 'comprehensive', 'innovative'],
                'complexity_preference': 'expert',
                'action_orientation': 'innovation-driven',
                'decision_style': 'research-based',
                'communication_style': 'scholarly',
                'domain_expertise': ['academic_research'],
                'content_length_preference': 'long',
                'detail_level': 'expert'
            },
            
            UniversalPersona.CLINICAL_RESEARCHER: {
                'primary_focus': ['clinical trials', 'patient data', 'medical research', 'healthcare outcomes'],
                'secondary_focus': ['ethics', 'regulatory compliance', 'statistical analysis', 'publication'],
                'preferred_content': ['evidence-based', 'methodological', 'regulatory', 'ethical'],
                'complexity_preference': 'expert',
                'action_orientation': 'evidence-driven',
                'decision_style': 'clinical-evidence-based',
                'communication_style': 'medical-professional',
                'domain_expertise': ['healthcare_medical', 'academic_research'],
                'content_length_preference': 'long',
                'detail_level': 'comprehensive'
            },
            
            UniversalPersona.PHARMACEUTICAL_SCIENTIST: {
                'primary_focus': ['drug development', 'pharmacology', 'clinical trials', 'regulatory affairs'],
                'secondary_focus': ['molecular biology', 'toxicology', 'formulation', 'quality control'],
                'preferred_content': ['technical', 'regulatory', 'evidence-based', 'systematic'],
                'complexity_preference': 'expert',
                'action_orientation': 'development-focused',
                'decision_style': 'scientific-evidence-based',
                'communication_style': 'technical-professional',
                'domain_expertise': ['pharmaceuticals', 'healthcare_medical'],
                'content_length_preference': 'long',
                'detail_level': 'technical'
            },
            
            UniversalPersona.BIOTECH_ANALYST: {
                'primary_focus': ['biotechnology assessment', 'market analysis', 'technology evaluation', 'investment research'],
                'secondary_focus': ['pipeline analysis', 'competitive landscape', 'regulatory pathways', 'commercial potential'],
                'preferred_content': ['analytical', 'market-focused', 'technology-based', 'strategic'],
                'complexity_preference': 'advanced',
                'action_orientation': 'analysis-driven',
                'decision_style': 'market-evidence-based',
                'communication_style': 'analytical-professional',
                'domain_expertise': ['pharmaceuticals', 'finance_banking'],
                'content_length_preference': 'long',
                'detail_level': 'comprehensive'
            },
            
            UniversalPersona.VENTURE_CAPITALIST: {
                'primary_focus': ['investment opportunities', 'due diligence', 'portfolio management', 'market trends'],
                'secondary_focus': ['startup evaluation', 'risk assessment', 'exit strategies', 'industry analysis'],
                'preferred_content': ['strategic', 'market-focused', 'risk-based', 'opportunity-driven'],
                'complexity_preference': 'advanced',
                'action_orientation': 'opportunity-driven',
                'decision_style': 'risk-reward-based',
                'communication_style': 'business-strategic',
                'domain_expertise': ['finance_banking', 'business_operations'],
                'content_length_preference': 'medium',
                'detail_level': 'strategic'
            },
            
            UniversalPersona.HEDGE_FUND_MANAGER: {
                'primary_focus': ['portfolio strategy', 'risk management', 'market analysis', 'performance optimization'],
                'secondary_focus': ['quantitative analysis', 'derivatives', 'algorithmic trading', 'macroeconomic trends'],
                'preferred_content': ['quantitative', 'analytical', 'strategic', 'performance-driven'],
                'complexity_preference': 'expert',
                'action_orientation': 'performance-driven',
                'decision_style': 'quantitative-analytical',
                'communication_style': 'financial-professional',
                'domain_expertise': ['finance_banking'],
                'content_length_preference': 'long',
                'detail_level': 'comprehensive'
            },
            
            UniversalPersona.PORTFOLIO_MANAGER: {
                'primary_focus': ['asset allocation', 'portfolio construction', 'risk management', 'performance tracking'],
                'secondary_focus': ['client relations', 'market research', 'investment strategy', 'compliance'],
                'preferred_content': ['strategic', 'analytical', 'client-focused', 'performance-based'],
                'complexity_preference': 'advanced',
                'action_orientation': 'strategy-driven',
                'decision_style': 'portfolio-optimization-based',
                'communication_style': 'client-professional',
                'domain_expertise': ['finance_banking'],
                'content_length_preference': 'medium',
                'detail_level': 'strategic'
            },
            
            UniversalPersona.QUANTITATIVE_ANALYST: {
                'primary_focus': ['mathematical modeling', 'statistical analysis', 'algorithm development', 'risk modeling'],
                'secondary_focus': ['data mining', 'backtesting', 'optimization', 'programming'],
                'preferred_content': ['quantitative', 'technical', 'mathematical', 'algorithmic'],
                'complexity_preference': 'expert',
                'action_orientation': 'model-driven',
                'decision_style': 'quantitative-based',
                'communication_style': 'technical-analytical',
                'domain_expertise': ['finance_banking', 'technology_software'],
                'content_length_preference': 'long',
                'detail_level': 'technical'
            },
            
            UniversalPersona.RISK_ANALYST: {
                'primary_focus': ['risk assessment', 'risk modeling', 'compliance', 'regulatory analysis'],
                'secondary_focus': ['stress testing', 'scenario analysis', 'reporting', 'mitigation strategies'],
                'preferred_content': ['analytical', 'regulatory', 'systematic', 'comprehensive'],
                'complexity_preference': 'advanced',
                'action_orientation': 'risk-focused',
                'decision_style': 'risk-based',
                'communication_style': 'regulatory-professional',
                'domain_expertise': ['finance_banking', 'legal_compliance'],
                'content_length_preference': 'long',
                'detail_level': 'comprehensive'
            },
            
            UniversalPersona.COMPLIANCE_OFFICER: {
                'primary_focus': ['regulatory compliance', 'policy enforcement', 'audit support', 'risk mitigation'],
                'secondary_focus': ['training', 'documentation', 'monitoring', 'reporting'],
                'preferred_content': ['regulatory', 'procedural', 'systematic', 'policy-based'],
                'complexity_preference': 'intermediate',
                'action_orientation': 'compliance-driven',
                'decision_style': 'regulatory-based',
                'communication_style': 'formal-regulatory',
                'domain_expertise': ['legal_compliance', 'business_operations'],
                'content_length_preference': 'medium',
                'detail_level': 'comprehensive'
            },
            
            UniversalPersona.MANAGEMENT_CONSULTANT: {
                'primary_focus': ['strategy development', 'process improvement', 'organizational change', 'performance optimization'],
                'secondary_focus': ['client engagement', 'project management', 'analysis', 'recommendations'],
                'preferred_content': ['strategic', 'analytical', 'structured', 'client-focused'],
                'complexity_preference': 'advanced',
                'action_orientation': 'solution-driven',
                'decision_style': 'client-value-based',
                'communication_style': 'professional-consulting',
                'domain_expertise': ['consulting', 'business_operations'],
                'content_length_preference': 'medium',
                'detail_level': 'strategic'
            },
            
            UniversalPersona.STRATEGY_CONSULTANT: {
                'primary_focus': ['strategic planning', 'market analysis', 'competitive positioning', 'growth strategies'],
                'secondary_focus': ['scenario planning', 'business model design', 'innovation strategy', 'transformation'],
                'preferred_content': ['strategic', 'forward-looking', 'analytical', 'comprehensive'],
                'complexity_preference': 'expert',
                'action_orientation': 'strategy-driven',
                'decision_style': 'strategic-analytical',
                'communication_style': 'executive-level',
                'domain_expertise': ['consulting', 'business_operations'],
                'content_length_preference': 'long',
                'detail_level': 'strategic'
            },
            
            UniversalPersona.OPERATIONS_MANAGER: {
                'primary_focus': ['operational efficiency', 'process management', 'resource optimization', 'quality control'],
                'secondary_focus': ['team management', 'performance metrics', 'continuous improvement', 'cost management'],
                'preferred_content': ['operational', 'practical', 'systematic', 'efficiency-focused'],
                'complexity_preference': 'intermediate',
                'action_orientation': 'efficiency-driven',
                'decision_style': 'operational-based',
                'communication_style': 'managerial-practical',
                'domain_expertise': ['business_operations', 'manufacturing'],
                'content_length_preference': 'medium',
                'detail_level': 'practical'
            },
            
            UniversalPersona.MARKET_RESEARCHER: {
                'primary_focus': ['market analysis', 'consumer research', 'trend identification', 'competitive intelligence'],
                'secondary_focus': ['survey design', 'data analysis', 'reporting', 'insights generation'],
                'preferred_content': ['analytical', 'market-focused', 'data-driven', 'insight-rich'],
                'complexity_preference': 'advanced',
                'action_orientation': 'insight-driven',
                'decision_style': 'market-evidence-based',
                'communication_style': 'analytical-professional',
                'domain_expertise': ['marketing_sales', 'business_operations'],
                'content_length_preference': 'long',
                'detail_level': 'comprehensive'
            },
            
            UniversalPersona.ACADEMIC_ADVISOR: {
                'primary_focus': ['student guidance', 'curriculum planning', 'career counseling', 'academic support'],
                'secondary_focus': ['program development', 'student assessment', 'institutional policy', 'resource coordination'],
                'preferred_content': ['educational', 'supportive', 'structured', 'guidance-focused'],
                'complexity_preference': 'intermediate',
                'action_orientation': 'support-driven',
                'decision_style': 'student-centered',
                'communication_style': 'supportive-professional',
                'domain_expertise': ['educational'],
                'content_length_preference': 'medium',
                'detail_level': 'supportive'
            },
            
            UniversalPersona.TECHNICAL_WRITER: {
                'primary_focus': ['documentation', 'technical communication', 'content creation', 'user guides'],
                'secondary_focus': ['information architecture', 'audience analysis', 'editing', 'project coordination'],
                'preferred_content': ['clear', 'structured', 'user-focused', 'comprehensive'],
                'complexity_preference': 'intermediate',
                'action_orientation': 'communication-driven',
                'decision_style': 'audience-based',
                'communication_style': 'clear-professional',
                'domain_expertise': ['technology_software', 'business_operations'],
                'content_length_preference': 'medium',
                'detail_level': 'comprehensive'
            },
            
            UniversalPersona.SCIENCE_COMMUNICATOR: {
                'primary_focus': ['science communication', 'public engagement', 'content creation', 'education'],
                'secondary_focus': ['writing', 'media relations', 'event planning', 'audience engagement'],
                'preferred_content': ['accessible', 'engaging', 'accurate', 'educational'],
                'complexity_preference': 'intermediate',
                'action_orientation': 'communication-driven',
                'decision_style': 'audience-engagement-based',
                'communication_style': 'accessible-professional',
                'domain_expertise': ['academic_research', 'news_media'],
                'content_length_preference': 'medium',
                'detail_level': 'accessible'
            }
        }
        
        # Enhanced content patterns with more comprehensive coverage
        self.universal_content_patterns = {
            'procedural': {
                'indicators': ['step', 'process', 'procedure', 'method', 'workflow', 'protocol', 'guideline'],
                'structure': 'sequential',
                'language_style': 'instructional',
                'complexity_levels': ['basic', 'intermediate', 'advanced']
            },
            'analytical': {
                'indicators': ['analysis', 'data', 'metrics', 'evaluate', 'assess', 'examine', 'investigate'],
                'structure': 'logical',
                'language_style': 'objective',
                'complexity_levels': ['intermediate', 'advanced', 'expert']
            },
            'conceptual': {
                'indicators': ['concept', 'theory', 'principle', 'understand', 'explain', 'define', 'framework'],
                'structure': 'hierarchical',
                'language_style': 'educational',
                'complexity_levels': ['basic', 'intermediate', 'advanced']
            },
            'strategic': {
                'indicators': ['strategy', 'strategic', 'plan', 'planning', 'approach', 'vision', 'roadmap'],
                'structure': 'goal-oriented',
                'language_style': 'directive',
                'complexity_levels': ['intermediate', 'advanced', 'expert']
            },
            'technical': {
                'indicators': ['technical', 'system', 'implementation', 'development', 'architecture', 'engineering'],
                'structure': 'systematic',
                'language_style': 'precise',
                'complexity_levels': ['intermediate', 'advanced', 'expert']
            },
            'research': {
                'indicators': ['research', 'study', 'investigation', 'methodology', 'findings', 'literature'],
                'structure': 'methodological',
                'language_style': 'scholarly',
                'complexity_levels': ['advanced', 'expert', 'specialized']
            },
            'financial': {
                'indicators': ['financial', 'investment', 'portfolio', 'market', 'risk', 'valuation'],
                'structure': 'analytical',
                'language_style': 'professional',
                'complexity_levels': ['intermediate', 'advanced', 'expert']
            },
            'regulatory': {
                'indicators': ['regulatory', 'compliance', 'policy', 'governance', 'audit', 'legal'],
                'structure': 'systematic',
                'language_style': 'formal',
                'complexity_levels': ['intermediate', 'advanced']
            },
            'educational': {
                'indicators': ['learning', 'teaching', 'curriculum', 'assessment', 'instruction', 'pedagogy'],
                'structure': 'progressive',
                'language_style': 'supportive',
                'complexity_levels': ['basic', 'intermediate', 'advanced']
            },
            'clinical': {
                'indicators': ['clinical', 'medical', 'patient', 'treatment', 'diagnosis', 'healthcare'],
                'structure': 'evidence-based',
                'language_style': 'medical-professional',
                'complexity_levels': ['advanced', 'expert', 'specialized']
            }
        }
        
        # Job complexity indicators with enhanced granularity
        self.complexity_indicators = {
            JobComplexity.BASIC: ['simple', 'basic', 'introduction', 'getting started', 'beginner', 'fundamental', 'overview'],
            JobComplexity.INTERMEDIATE: ['detailed', 'comprehensive', 'thorough', 'complete', 'intermediate', 'standard'],
            JobComplexity.ADVANCED: ['complex', 'sophisticated', 'expert', 'professional', 'enterprise', 'advanced'],
            JobComplexity.EXPERT: ['cutting-edge', 'research-level', 'innovative', 'state-of-the-art', 'pioneering'],
            JobComplexity.SPECIALIZED: ['specialized', 'niche', 'domain-specific', 'highly-technical', 'expert-level']
        }
        
        logger.info("🌐 Universal Generic Framework initialized with 30+ personas")
    
    def detect_universal_persona(self, persona_input: str, job_context: str) -> Tuple[UniversalPersona, float]:
        """Enhanced universal persona detection with expanded patterns"""
        
        persona_lower = persona_input.lower().strip()
        job_lower = job_context.lower().strip()
        combined_text = f"{persona_lower} {job_lower}"
        
        # Comprehensive detection patterns for 30+ personas
        detection_patterns = {
            # Original personas with enhanced patterns
            UniversalPersona.HR_PROFESSIONAL: {
                'direct': ['hr', 'human resources', 'hr professional', 'people operations', 'talent management', 'hr manager'],
                'context': ['employee', 'hiring', 'onboarding', 'compliance', 'benefits', 'payroll', 'workforce', 'talent'],
                'actions': ['recruit', 'hire', 'onboard', 'manage employees', 'ensure compliance', 'develop talent']
            },
            
            UniversalPersona.BUSINESS_ANALYST: {
                'direct': ['business analyst', 'data analyst', 'business intelligence', 'analyst', 'ba'],
                'context': ['analyze', 'metrics', 'performance', 'insights', 'reporting', 'dashboard', 'kpi'],
                'actions': ['analyze data', 'create reports', 'measure performance', 'optimize', 'evaluate']
            },
            
            UniversalPersona.STUDENT: {
                'direct': ['student', 'learner', 'undergraduate', 'graduate', 'studying', 'pupil'],
                'context': ['study', 'learn', 'understand', 'exam', 'assignment', 'homework', 'course', 'class'],
                'actions': ['study for', 'learn about', 'understand', 'prepare for exam', 'complete assignment']
            },
            
            UniversalPersona.RESEARCHER: {
                'direct': ['researcher', 'research scientist', 'academic', 'scholar', 'phd', 'scientist'],
                'context': ['research', 'investigate', 'literature', 'methodology', 'analysis', 'study', 'publication'],
                'actions': ['conduct research', 'investigate', 'analyze literature', 'validate', 'publish']
            },
            
            UniversalPersona.IT_PROFESSIONAL: {
                'direct': ['it professional', 'software engineer', 'developer', 'programmer', 'tech', 'it specialist'],
                'context': ['develop', 'code', 'program', 'system', 'application', 'software', 'technology'],
                'actions': ['develop software', 'write code', 'build systems', 'implement', 'deploy']
            },
            
            # New personas with comprehensive patterns
            UniversalPersona.INVESTMENT_ANALYST: {
                'direct': ['investment analyst', 'equity analyst', 'financial analyst', 'research analyst', 'investment research'],
                'context': ['investment', 'valuation', 'financial analysis', 'market research', 'equity', 'portfolio', 'stocks'],
                'actions': ['analyze investments', 'value companies', 'research markets', 'evaluate securities', 'recommend investments']
            },
            
            UniversalPersona.UNDERGRADUATE_CHEMISTRY_STUDENT: {
                'direct': ['chemistry student', 'undergraduate chemistry', 'chem student', 'chemistry major', 'undergrad chemistry'],
                'context': ['chemistry', 'chemical', 'organic chemistry', 'lab', 'molecules', 'reactions', 'experiments'],
                'actions': ['study chemistry', 'perform experiments', 'analyze compounds', 'learn reactions', 'understand molecules']
            },
            
            UniversalPersona.GRADUATE_RESEARCH_STUDENT: {
                'direct': ['graduate student', 'grad student', 'masters student', 'phd student', 'graduate researcher'],
                'context': ['graduate', 'thesis', 'research', 'dissertation', 'advisor', 'graduate school', 'masters', 'phd'],
                'actions': ['conduct research', 'write thesis', 'analyze data', 'review literature', 'develop methodology']
            },
            
            UniversalPersona.POSTDOCTORAL_RESEARCHER: {
                'direct': ['postdoc', 'postdoctoral researcher', 'post-doctoral', 'postdoctoral fellow', 'research fellow'],
                'context': ['postdoc', 'research', 'fellowship', 'academic', 'laboratory', 'publication', 'grant'],
                'actions': ['conduct research', 'publish papers', 'write grants', 'mentor students', 'develop methods']
            },
            
            UniversalPersona.CLINICAL_RESEARCHER: {
                'direct': ['clinical researcher', 'clinical research', 'medical researcher', 'clinical scientist', 'clinical investigator'],
                'context': ['clinical', 'medical', 'patient', 'trial', 'healthcare', 'medicine', 'clinical study'],
                'actions': ['conduct clinical trials', 'research treatments', 'analyze patient data', 'study diseases', 'develop therapies']
            },
            
            UniversalPersona.PHARMACEUTICAL_SCIENTIST: {
                'direct': ['pharmaceutical scientist', 'pharma scientist', 'drug researcher', 'pharmaceutical researcher'],
                'context': ['pharmaceutical', 'drug', 'medicine', 'pharma', 'therapeutics', 'clinical', 'regulatory'],
                'actions': ['develop drugs', 'research pharmaceuticals', 'conduct trials', 'analyze compounds', 'study therapeutics']
            },
            
            UniversalPersona.BIOTECH_ANALYST: {
                'direct': ['biotech analyst', 'biotechnology analyst', 'biotech research analyst', 'life sciences analyst'],
                'context': ['biotech', 'biotechnology', 'life sciences', 'pharmaceutical', 'medical devices', 'healthcare'],
                'actions': ['analyze biotech', 'research companies', 'evaluate pipelines', 'assess technologies', 'study markets']
            },
            
            UniversalPersona.VENTURE_CAPITALIST: {
                'direct': ['venture capitalist', 'vc', 'venture capital', 'investor', 'venture partner'],
                'context': ['venture', 'investment', 'startup', 'portfolio', 'funding', 'equity', 'due diligence'],
                'actions': ['invest in startups', 'evaluate opportunities', 'conduct due diligence', 'manage portfolio', 'mentor entrepreneurs']
            },
            
            UniversalPersona.HEDGE_FUND_MANAGER: {
                'direct': ['hedge fund manager', 'fund manager', 'portfolio manager', 'hedge fund', 'alternative investments'],
                'context': ['hedge fund', 'portfolio', 'investment', 'trading', 'risk management', 'alpha', 'performance'],
                'actions': ['manage portfolio', 'execute trades', 'manage risk', 'generate alpha', 'analyze markets']
            },
            
            UniversalPersona.PORTFOLIO_MANAGER: {
                'direct': ['portfolio manager', 'asset manager', 'investment manager', 'fund manager'],
                'context': ['portfolio', 'asset allocation', 'investment', 'client', 'performance', 'risk', 'strategy'],
                'actions': ['manage portfolios', 'allocate assets', 'serve clients', 'optimize performance', 'manage risk']
            },
            
            UniversalPersona.QUANTITATIVE_ANALYST: {
                'direct': ['quantitative analyst', 'quant', 'quant analyst', 'quantitative researcher', 'financial engineer'],
                'context': ['quantitative', 'mathematical', 'modeling', 'algorithms', 'statistics', 'programming', 'derivatives'],
                'actions': ['build models', 'develop algorithms', 'analyze data', 'program systems', 'quantify risk']
            },
            
            UniversalPersona.RISK_ANALYST: {
                'direct': ['risk analyst', 'risk manager', 'risk management', 'credit analyst', 'operational risk'],
                'context': ['risk', 'risk management', 'compliance', 'regulatory', 'audit', 'control', 'mitigation'],
                'actions': ['assess risk', 'manage risk', 'ensure compliance', 'analyze exposures', 'develop controls']
            },
            
            UniversalPersona.COMPLIANCE_OFFICER: {
                'direct': ['compliance officer', 'compliance manager', 'regulatory compliance', 'compliance specialist'],
                'context': ['compliance', 'regulatory', 'audit', 'policy', 'governance', 'risk', 'legal'],
                'actions': ['ensure compliance', 'manage regulatory', 'conduct audits', 'develop policies', 'monitor adherence']
            },
            
            UniversalPersona.MANAGEMENT_CONSULTANT: {
                'direct': ['management consultant', 'consultant', 'strategy consultant', 'business consultant'],
                'context': ['consulting', 'strategy', 'management', 'client', 'project', 'analysis', 'recommendations'],
                'actions': ['advise clients', 'develop strategies', 'analyze problems', 'implement solutions', 'manage projects']
            },
            
            UniversalPersona.STRATEGY_CONSULTANT: {
                'direct': ['strategy consultant', 'strategic consultant', 'business strategy', 'strategy advisor'],
                'context': ['strategy', 'strategic', 'planning', 'competitive', 'market', 'growth', 'transformation'],
                'actions': ['develop strategy', 'analyze markets', 'plan growth', 'assess competition', 'advise executives']
            },
            
            UniversalPersona.OPERATIONS_MANAGER: {
                'direct': ['operations manager', 'ops manager', 'operational manager', 'operations director'],
                'context': ['operations', 'operational', 'process', 'efficiency', 'productivity', 'management', 'team'],
                'actions': ['manage operations', 'optimize processes', 'improve efficiency', 'lead teams', 'control costs']
            },
            
            UniversalPersona.MARKET_RESEARCHER: {
                'direct': ['market researcher', 'market research analyst', 'consumer researcher', 'market intelligence'],
                'context': ['market research', 'consumer', 'market', 'survey', 'insights', 'trends', 'competitive'],
                'actions': ['research markets', 'analyze consumers', 'conduct surveys', 'generate insights', 'study trends']
            },
            
            UniversalPersona.ACADEMIC_ADVISOR: {
                'direct': ['academic advisor', 'student advisor', 'academic counselor', 'faculty advisor'],
                'context': ['academic', 'student', 'advising', 'curriculum', 'degree', 'course', 'guidance'],
                'actions': ['advise students', 'plan curriculum', 'provide guidance', 'track progress', 'support academic goals']
            },
            
            UniversalPersona.TECHNICAL_WRITER: {
                'direct': ['technical writer', 'documentation specialist', 'content writer', 'technical communicator'],
                'context': ['technical writing', 'documentation', 'content', 'user guide', 'manual', 'communication'],
                'actions': ['write documentation', 'create content', 'develop guides', 'communicate technical', 'edit materials']
            },
            
            UniversalPersona.SCIENCE_COMMUNICATOR: {
                'direct': ['science communicator', 'science writer', 'science journalist', 'public engagement'],
                'context': ['science communication', 'public', 'outreach', 'education', 'media', 'engagement', 'writing'],
                'actions': ['communicate science', 'engage public', 'write articles', 'educate audiences', 'translate research']
            }
        }
        
        best_persona = UniversalPersona.RESEARCHER  # Default fallback
        best_score = 0.0
        
        # Enhanced scoring algorithm
        for persona_type, patterns in detection_patterns.items():
            score = 0.0
            
            # Direct mentions (highest weight)
            for direct_term in patterns['direct']:
                if direct_term in persona_lower:
                    score += 25  # Increased weight
            
            # Context indicators (high weight)
            for context_term in patterns['context']:
                if context_term in combined_text:
                    score += 12  # Increased weight
            
            # Action indicators (medium weight)
            for action_term in patterns['actions']:
                if action_term in combined_text:
                    score += 8  # Increased weight
            
            # Boost score for exact matches
            if persona_lower in patterns['direct']:
                score += 30
            
            if score > best_score:
                best_score = score
                best_persona = persona_type
        
        # Calculate confidence (0-1 scale) with enhanced normalization
        confidence = min(best_score / 70.0, 1.0)  # Adjusted for higher possible scores
        
        return best_persona, confidence
    
    def detect_job_complexity(self, job_text: str, persona: UniversalPersona) -> Tuple[JobComplexity, float]:
        """Enhanced job complexity detection"""
        
        job_lower = job_text.lower()
        complexity_scores = {}
        
        # Enhanced complexity detection
        for complexity, indicators in self.complexity_indicators.items():
            score = sum(1 for indicator in indicators if indicator in job_lower)
            if score > 0:
                complexity_scores[complexity] = score
        
        if complexity_scores:
            best_complexity = max(complexity_scores.keys(), key=lambda x: complexity_scores[x])
            confidence = min(complexity_scores[best_complexity] / 3.0, 1.0)  # Normalize
        else:
            # Enhanced default complexity based on persona and content analysis
            persona_characteristics = self.persona_characteristics.get(persona, {})
            base_complexity = persona_characteristics.get('complexity_preference', 'intermediate')
            
            # Content-based adjustment
            word_count = len(job_text.split())
            technical_terms = len(re.findall(r'\b[a-zA-Z]{8,}\b', job_text))
            
            if word_count > 100 or technical_terms > 10:
                if base_complexity == 'basic':
                    best_complexity = JobComplexity.INTERMEDIATE
                elif base_complexity == 'intermediate':
                    best_complexity = JobComplexity.ADVANCED
                else:
                    best_complexity = getattr(JobComplexity, base_complexity.upper(), JobComplexity.INTERMEDIATE)
            else:
                best_complexity = getattr(JobComplexity, base_complexity.upper(), JobComplexity.INTERMEDIATE)
            
            confidence = 0.6  # Moderate confidence for inferred complexity
        
        return best_complexity, confidence
    
    def analyze_content_patterns(self, content: str) -> Dict:
        """Enhanced content pattern analysis"""
        
        content_lower = content.lower()
        pattern_analysis = {}
        
        for pattern_type, pattern_data in self.universal_content_patterns.items():
            indicators = pattern_data['indicators']
            
            # Enhanced pattern matching with weighting
            indicator_matches = 0
            weighted_score = 0
            
            for indicator in indicators:
                if indicator in content_lower:
                    indicator_matches += 1
                    # Weight longer, more specific indicators more heavily
                    weight = len(indicator) / 10.0
                    weighted_score += weight
            
            pattern_strength = (indicator_matches / len(indicators)) * (1 + weighted_score / len(indicators))
            
            pattern_analysis[pattern_type] = {
                'strength': min(pattern_strength, 1.0),
                'structure': pattern_data['structure'],
                'language_style': pattern_data['language_style'],
                'detected_indicators': [ind for ind in indicators if ind in content_lower],
                'complexity_levels': pattern_data['complexity_levels'],
                'weighted_score': weighted_score
            }
        
        # Determine dominant pattern with enhanced logic
        if pattern_analysis:
            dominant_pattern = max(pattern_analysis.keys(), 
                                 key=lambda x: pattern_analysis[x]['strength'])
            
            # Ensure minimum threshold for dominance
            if pattern_analysis[dominant_pattern]['strength'] < 0.1:
                dominant_pattern = 'conceptual'  # Default fallback
        else:
            dominant_pattern = 'conceptual'
        
        return {
            'patterns': pattern_analysis,
            'dominant_pattern': dominant_pattern,
            'pattern_confidence': pattern_analysis.get(dominant_pattern, {}).get('strength', 0.0),
            'pattern_diversity': len([p for p, data in pattern_analysis.items() if data['strength'] > 0.1])
        }
    
    def get_persona_adaptive_weights(self, persona: UniversalPersona) -> Dict[str, float]:
        """Enhanced persona-adaptive weights"""
        
        characteristics = self.persona_characteristics.get(persona, {})
        
        # Enhanced base weights
        base_weights = {
            'keyword_relevance': 0.20,          # Reduced slightly to allow more content through
            'content_uniqueness': 0.18,         # Balanced for diversity
            'actionability_score': 0.18,        # Balanced for practical value
            'persona_context_fit': 0.15,        # Persona alignment
            'quality_indicators': 0.12,         # Content quality
            'temporal_relevance': 0.08,         # Recency/currency
            'structural_coherence': 0.06,       # Organization
            'cross_domain_applicability': 0.03  # Versatility
        }
        
        # Enhanced persona-specific adjustments
        action_orientation = characteristics.get('action_orientation', 'balanced')
        complexity_preference = characteristics.get('complexity_preference', 'intermediate')
        
        # Adjust based on action orientation
        if action_orientation == 'process-driven':
            base_weights['actionability_score'] += 0.05
            base_weights['structural_coherence'] += 0.03
            base_weights['keyword_relevance'] -= 0.03
        elif action_orientation == 'data-driven':
            base_weights['quality_indicators'] += 0.05
            base_weights['keyword_relevance'] += 0.03
            base_weights['actionability_score'] -= 0.03
        elif action_orientation == 'learning-focused':
            base_weights['structural_coherence'] += 0.04
            base_weights['quality_indicators'] += 0.03
            base_weights['content_uniqueness'] += 0.03
            base_weights['keyword_relevance'] -= 0.05  # More lenient for learning content
        elif action_orientation == 'inquiry-driven':
            base_weights['content_uniqueness'] += 0.05
            base_weights['quality_indicators'] += 0.04
            base_weights['keyword_relevance'] -= 0.04
        elif action_orientation == 'solution-focused':
            base_weights['actionability_score'] += 0.04
            base_weights['keyword_relevance'] += 0.03
            base_weights['content_uniqueness'] -= 0.02
        
        # Adjust based on complexity preference
        if complexity_preference == 'expert':
            base_weights['content_uniqueness'] += 0.04
            base_weights['quality_indicators'] += 0.04
            base_weights['keyword_relevance'] -= 0.03
        elif complexity_preference == 'basic':
            base_weights['structural_coherence'] += 0.03
            base_weights['keyword_relevance'] += 0.02
            base_weights['content_uniqueness'] -= 0.02
        elif complexity_preference == 'specialized':
            base_weights['quality_indicators'] += 0.06
            base_weights['persona_context_fit'] += 0.04
            base_weights['keyword_relevance'] -= 0.05
        
        # Persona-specific fine-tuning
        if persona in [UniversalPersona.INVESTMENT_ANALYST, UniversalPersona.BIOTECH_ANALYST, 
                      UniversalPersona.QUANTITATIVE_ANALYST]:
            base_weights['quality_indicators'] += 0.05
            base_weights['keyword_relevance'] += 0.03
        elif persona in [UniversalPersona.UNDERGRADUATE_CHEMISTRY_STUDENT, UniversalPersona.STUDENT]:
            base_weights['structural_coherence'] += 0.04
            base_weights['keyword_relevance'] -= 0.03  # More lenient for students
        elif persona in [UniversalPersona.RESEARCHER, UniversalPersona.POSTDOCTORAL_RESEARCHER]:
            base_weights['content_uniqueness'] += 0.04
            base_weights['quality_indicators'] += 0.03
        
        # Normalize weights to ensure they sum to 1.0
        total_weight = sum(base_weights.values())
        normalized_weights = {k: v / total_weight for k, v in base_weights.items()}
        
        return normalized_weights
    
    def generate_universal_synthesis_strategy(self, content: str, persona: UniversalPersona, 
                                            job_requirements: Dict) -> str:
        """Enhanced universal synthesis strategy generation"""
        
        # Analyze content patterns
        pattern_analysis = self.analyze_content_patterns(content)
        dominant_pattern = pattern_analysis['dominant_pattern']
        
        # Get persona characteristics
        characteristics = self.persona_characteristics.get(persona, {})
        action_orientation = characteristics.get('action_orientation', 'solution-focused')
        complexity_preference = characteristics.get('complexity_preference', 'intermediate')
        
        # Enhanced strategy mapping with more nuanced logic
        strategy_mapping = {
            ('procedural', 'process-driven'): 'process_guidance',
            ('analytical', 'data-driven'): 'decision_support',
            ('conceptual', 'learning-focused'): 'skill_development',
            ('strategic', 'inquiry-driven'): 'knowledge_building',
            ('technical', 'solution-focused'): 'technical_implementation',
            ('research', 'inquiry-driven'): 'knowledge_building',
            ('financial', 'data-driven'): 'analytical_framework',
            ('regulatory', 'process-driven'): 'process_guidance',
            ('educational', 'learning-focused'): 'skill_development',
            ('clinical', 'evidence-driven'): 'decision_support'
        }
        
        # Primary strategy selection
        strategy_key = (dominant_pattern, action_orientation)
        primary_strategy = strategy_mapping.get(strategy_key)
        
        # Fallback strategies based on persona type
        if not primary_strategy:
            persona_fallbacks = {
                UniversalPersona.INVESTMENT_ANALYST: 'analytical_framework',
                UniversalPersona.UNDERGRADUATE_CHEMISTRY_STUDENT: 'skill_development',
                UniversalPersona.GRADUATE_RESEARCH_STUDENT: 'knowledge_building',
                UniversalPersona.VENTURE_CAPITALIST: 'strategic_planning',
                UniversalPersona.CLINICAL_RESEARCHER: 'decision_support',
                UniversalPersona.PHARMACEUTICAL_SCIENTIST: 'technical_implementation',
                UniversalPersona.QUANTITATIVE_ANALYST: 'analytical_framework',
                UniversalPersona.COMPLIANCE_OFFICER: 'process_guidance',
                UniversalPersona.MANAGEMENT_CONSULTANT: 'strategic_planning',
                UniversalPersona.TECHNICAL_WRITER: 'skill_development'
            }
            
            primary_strategy = persona_fallbacks.get(persona, 'problem_solving')
        
        # Alternative strategies based on content characteristics
        if complexity_preference == 'expert' and primary_strategy not in ['knowledge_building', 'analytical_framework']:
            return 'knowledge_building'
        elif complexity_preference == 'basic' and primary_strategy not in ['skill_development', 'process_guidance']:
            return 'skill_development'
        
        return primary_strategy

# =============================================================================
# ENHANCED MULTI-DIMENSIONAL RANKING ENGINE WITH REDUCED THRESHOLDS
# =============================================================================

class EnhancedMultiDimensionalRanker:
    """Enhanced multi-dimensional ranking with more lenient thresholds for better content selection"""
    
    def __init__(self):
        self.universal_framework = UniversalGenericFramework()
        
        # Enhanced ranking dimensions with adjusted weights
        self.ranking_dimensions = {
            'keyword_relevance': 0.20,        # Reduced from 0.22 for more lenient matching
            'content_uniqueness': 0.16,       # Reduced from 0.18 for more diversity
            'actionability_score': 0.16,      # Reduced from 0.18 for broader inclusion
            'persona_context_fit': 0.14,      # Reduced from 0.15 for wider selection
            'quality_indicators': 0.12,       # Same - important for quality
            'temporal_relevance': 0.10,       # Increased from 0.08 for more current content
            'structural_coherence': 0.08,     # Increased from 0.04 for better organization
            'cross_domain_applicability': 0.04  # Increased from 0.03 for versatility
        }
        
        # More lenient quality thresholds
        self.base_quality_thresholds = {
            'minimum_relevance': 0.25,        # Reduced from 0.4 for more content
            'minimum_quality': 0.30,          # Reduced from 0.5 for broader inclusion
            'minimum_uniqueness': 0.20,       # Reduced from 0.3 for more diversity
            'minimum_length': 80,              # Reduced from 100 for shorter content
            'maximum_length': 8000             # Increased from 5000 for longer content
        }
        
        logger.info("🎯 Enhanced Multi-Dimensional Ranker initialized with lenient thresholds")
    
    def rank_sections_comprehensively(self, sections: List[Dict], job_requirements: Dict,
                                    persona: UniversalPersona, selected_sections: List[Dict] = None) -> List[Dict]:
        """Comprehensive section ranking with enhanced lenient scoring"""
        
        if not sections:
            return []
        
        if selected_sections is None:
            selected_sections = []
        
        # Get persona-adaptive weights
        adaptive_weights = self.universal_framework.get_persona_adaptive_weights(persona)
        
        # Calculate dimension scores for each section with enhanced algorithms
        scored_sections = []
        
        for section in sections:
            # Enhanced dimension scoring
            dimension_scores = self._calculate_enhanced_dimension_scores(
                section, job_requirements, persona, selected_sections
            )
            
            # Apply adaptive weighting
            weighted_scores = self._apply_adaptive_weighting(dimension_scores, adaptive_weights)
            
            # Calculate composite score with boost mechanisms
            composite_score = sum(weighted_scores.values())
            
            # Apply persona-specific boosts
            composite_score = self._apply_persona_specific_boost(
                composite_score, section, persona, job_requirements
            )
            
            # Generate enhanced explanation
            explanation = self._generate_enhanced_explanation(
                dimension_scores, weighted_scores, persona
            )
            
            # Calculate multi-factor confidence
            confidence = self._calculate_multi_factor_confidence(dimension_scores, weighted_scores)
            
            enhanced_section = section.copy()
            enhanced_section.update({
                'multidimensional_score': composite_score,
                'dimension_scores': dimension_scores,
                'weighted_scores': weighted_scores,
                'ranking_explanation': explanation,
                'confidence_level': confidence,
                'persona_alignment': dimension_scores.get('persona_context_fit', 0.0),
                'quality_tier': self._determine_quality_tier(composite_score),
                'content_category': self._categorize_content(section, persona)
            })
            
            scored_sections.append(enhanced_section)
        
        # Enhanced sorting with multiple criteria
        scored_sections.sort(key=lambda x: (
            x['multidimensional_score'],
            x['confidence_level'],
            x.get('content_uniqueness', 0.0)
        ), reverse=True)
        
        logger.info(f"🎯 Enhanced multi-dimensional ranking: {len(sections)} sections processed")
        
        return scored_sections
    
    def _calculate_enhanced_dimension_scores(self, section: Dict, job_requirements: Dict,
                                           persona: UniversalPersona, selected_sections: List[Dict]) -> Dict[str, float]:
        """Calculate enhanced dimension scores with more generous scoring"""
        
        title = section.get('title', '')
        content = section.get('content', '')
        combined_text = f"{title} {content}".lower()
        
        scores = {}
        
        # 1. Enhanced Keyword Relevance (more generous)
        scores['keyword_relevance'] = self._calculate_enhanced_keyword_relevance(
            combined_text, job_requirements, persona
        )
        
        # 2. Content Uniqueness (more lenient)
        scores['content_uniqueness'] = self._calculate_enhanced_content_uniqueness(
            content, selected_sections
        )
        
        # 3. Enhanced Actionability (broader definition)
        scores['actionability_score'] = self._calculate_enhanced_actionability(
            content, job_requirements, persona
        )
        
        # 4. Enhanced Persona Context Fit (more inclusive)
        scores['persona_context_fit'] = self._calculate_enhanced_persona_fit(
            combined_text, persona, job_requirements
        )
        
        # 5. Enhanced Quality Indicators (more balanced)
        scores['quality_indicators'] = self._calculate_enhanced_quality(
            title, content, persona
        )
        
        # 6. Enhanced Temporal Relevance
        scores['temporal_relevance'] = self._calculate_enhanced_temporal_relevance(
            content, job_requirements
        )
        
        # 7. Enhanced Structural Coherence
        scores['structural_coherence'] = self._calculate_enhanced_structural_coherence(
            content, persona
        )
        
        # 8. Enhanced Cross-Domain Applicability
        scores['cross_domain_applicability'] = self._calculate_enhanced_cross_domain_applicability(
            content, job_requirements, persona
        )
        
        # Apply minimum score boosts to prevent zero scores
        for key in scores:
            if scores[key] < 0.1:
                scores[key] = min(0.1 + scores[key] * 0.5, 1.0)  # Boost very low scores
            scores[key] = max(0.0, min(1.0, scores[key]))  # Ensure bounds
        
        return scores
    
    def _calculate_enhanced_keyword_relevance(self, text: str, job_requirements: Dict, 
                                            persona: UniversalPersona) -> float:
        """Enhanced keyword relevance with more generous matching"""
        
        score = 0.0
        
        # Success keywords with context weighting and partial matching
        success_keywords = job_requirements.get('success_keywords', [])
        for keyword in success_keywords:
            if keyword and len(keyword) > 2:
                keyword_lower = keyword.lower()
                
                # Exact match (high score)
                if keyword_lower in text:
                    score += 0.15
                
                # Partial match for longer keywords (medium score)
                elif len(keyword_lower) > 6:
                    keyword_parts = keyword_lower.split()
                    partial_matches = sum(1 for part in keyword_parts if len(part) > 3 and part in text)
                    if partial_matches > 0:
                        score += 0.08 * (partial_matches / len(keyword_parts))
                
                # Stem matching for academic terms (low score)
                if keyword_lower.endswith(('tion', 'sion', 'ment', 'ness', 'able', 'ible')):
                    stem = keyword_lower[:-4] if len(keyword_lower) > 6 else keyword_lower[:-2]
                    if stem in text:
                        score += 0.05
        
        # Action verbs with implementation context (more generous)
        action_verbs = job_requirements.get('action_verbs', [])
        for verb in action_verbs:
            if verb and verb.lower() in text:
                # Base score for presence
                base_score = 0.10
                
                # Context bonus for implementation-related terms
                implementation_context = any(impl in text for impl in 
                                           ['how to', 'steps', 'method', 'approach', 'technique', 'way to'])
                multiplier = 1.3 if implementation_context else 1.0
                score += base_score * multiplier
        
        # Target objects with specificity bonus (more inclusive)
        target_objects = job_requirements.get('target_objects', [])
        for obj in target_objects:
            if obj and len(obj) > 2:
                obj_lower = obj.lower()
                if obj_lower in text:
                    # Base score
                    base_score = 0.10
                    
                    # Specificity bonus for longer terms
                    specificity_bonus = 1.0 + (len(obj_lower) - 5) * 0.02 if len(obj_lower) > 5 else 1.0
                    score += base_score * min(specificity_bonus, 1.5)
                
                # Plural/singular matching
                elif obj_lower.endswith('s') and obj_lower[:-1] in text:
                    score += 0.08
                elif not obj_lower.endswith('s') and f"{obj_lower}s" in text:
                    score += 0.08
        
        # Key themes with domain relevance (more generous)
        key_themes = job_requirements.get('key_themes', [])
        for theme in key_themes:
            if theme and len(theme) > 2:
                theme_lower = theme.lower()
                if theme_lower in text:
                    score += 0.08
                
                # Partial theme matching for compound terms
                if ' ' in theme_lower:
                    theme_words = theme_lower.split()
                    matches = sum(1 for word in theme_words if len(word) > 3 and word in text)
                    if matches > 0:
                        score += 0.05 * (matches / len(theme_words))
        
        # Domain-specific term bonus
        persona_keywords = self._get_persona_domain_keywords(persona)
        domain_matches = sum(1 for kw in persona_keywords if kw in text)
        if domain_matches > 0:
            score += min(0.15, domain_matches * 0.03)
        
        return min(score, 1.0)
    
    def _get_persona_domain_keywords(self, persona: UniversalPersona) -> List[str]:
        """Get domain-specific keywords for persona"""
        
        domain_keywords = {
            UniversalPersona.INVESTMENT_ANALYST: [
                'financial', 'analysis', 'valuation', 'market', 'investment', 'portfolio', 
                'equity', 'revenue', 'earnings', 'growth', 'risk', 'return'
            ],
            UniversalPersona.UNDERGRADUATE_CHEMISTRY_STUDENT: [
                'chemical', 'chemistry', 'molecular', 'reaction', 'compound', 'element',
                'organic', 'inorganic', 'structure', 'formula', 'laboratory', 'experiment'
            ],
            UniversalPersona.RESEARCHER: [
                'research', 'study', 'analysis', 'methodology', 'literature', 'findings',
                'investigation', 'evidence', 'data', 'results', 'conclusion', 'hypothesis'
            ],
            UniversalPersona.GRADUATE_RESEARCH_STUDENT: [
                'research', 'thesis', 'dissertation', 'methodology', 'literature', 'analysis',
                'academic', 'scholarly', 'investigation', 'study', 'findings', 'publication'
            ],
            UniversalPersona.CLINICAL_RESEARCHER: [
                'clinical', 'medical', 'patient', 'treatment', 'therapy', 'trial',
                'healthcare', 'diagnosis', 'therapeutic', 'medicine', 'disease', 'health'
            ],
            UniversalPersona.BIOTECH_ANALYST: [
                'biotechnology', 'biotech', 'pharmaceutical', 'drug', 'therapeutic', 'clinical',
                'pipeline', 'development', 'regulatory', 'approval', 'market', 'technology'
            ]
        }
        
        return domain_keywords.get(persona, ['analysis', 'methodology', 'approach', 'implementation'])
    
    def _calculate_enhanced_content_uniqueness(self, content: str, selected_sections: List[Dict]) -> float:
        """Enhanced content uniqueness with more lenient criteria"""
        
        if not selected_sections:
            return 0.9  # High uniqueness for first selection
        
        current_words = set(re.findall(r'\b[a-zA-Z]{3,}\b', content.lower()))
        current_phrases = self._extract_meaningful_phrases(content)
        
        max_word_similarity = 0.0
        max_phrase_similarity = 0.0
        
        for selected in selected_sections:
            selected_content = selected.get('content', '')
            selected_words = set(re.findall(r'\b[a-zA-Z]{3,}\b', selected_content.lower()))
            selected_phrases = self._extract_meaningful_phrases(selected_content)
            
            # Word-level similarity
            if current_words and selected_words:
                intersection = current_words.intersection(selected_words)
                union = current_words.union(selected_words)
                word_similarity = len(intersection) / len(union)
                max_word_similarity = max(max_word_similarity, word_similarity)
            
            # Phrase-level similarity
            if current_phrases and selected_phrases:
                phrase_intersection = current_phrases.intersection(selected_phrases)
                phrase_union = current_phrases.union(selected_phrases)
                phrase_sim = len(phrase_intersection) / len(phrase_union)
                max_phrase_similarity = max(max_phrase_similarity, phrase_sim)
        
        # Enhanced uniqueness factors
        technical_terms = len(re.findall(r'\b[A-Z][a-z]+\b', content))
        specific_numbers = len(re.findall(r'\b\d+(?:\.\d+)?[%$]?\b', content))
        domain_terms = len([w for w in current_words if len(w) > 8])
        proper_nouns = len(re.findall(r'\b[A-Z][A-Z]*[a-z]+\b', content))
        
        uniqueness_bonus = min(0.3, (technical_terms + specific_numbers + domain_terms + proper_nouns) * 0.02)
        
        # More generous uniqueness calculation
        word_uniqueness = 1.0 - min(max_word_similarity, 0.8)  # Cap similarity penalty
        phrase_uniqueness = 1.0 - min(max_phrase_similarity, 0.7)  # Cap similarity penalty
        
        overall_uniqueness = (word_uniqueness * 0.5 + phrase_uniqueness * 0.3 + uniqueness_bonus * 0.2)
        
        return min(overall_uniqueness, 1.0)
    
    def _extract_meaningful_phrases(self, content: str) -> Set[str]:
        """Extract meaningful phrases with enhanced recognition"""
        
        phrases = set()
        words = re.findall(r'\b[a-zA-Z]{3,}\b', content.lower())
        
        # Extract 2-4 word meaningful phrases
        for i in range(len(words) - 1):
            # 2-word phrases
            if i + 1 < len(words):
                phrase2 = f"{words[i]} {words[i+1]}"
                if (len(phrase2) > 8 and 
                    not any(stop in phrase2 for stop in ['the ', 'and ', 'for ', 'with ', 'this ', 'that '])):
                    phrases.add(phrase2)
            
            # 3-word phrases
            if i + 2 < len(words):
                phrase3 = f"{words[i]} {words[i+1]} {words[i+2]}"
                if (len(phrase3) > 15 and 
                    not any(stop in phrase3 for stop in ['the ', 'and ', 'for ', 'with '])):
                    phrases.add(phrase3)
        
        # Extract domain-specific compound terms
        compound_terms = re.findall(r'\b[a-zA-Z]+(?:[-_][a-zA-Z]+)+\b', content.lower())
        phrases.update([term for term in compound_terms if len(term) > 6])
        
        return phrases
    
    def _calculate_enhanced_actionability(self, content: str, job_requirements: Dict,
                                        persona: UniversalPersona) -> float:
        """Enhanced actionability with broader definition"""
        
        content_lower = content.lower()
        score = 0.0
        
        # Expanded action indicators
        action_indicators = [
            'use', 'create', 'build', 'develop', 'design', 'implement', 'apply', 'execute',
            'configure', 'setup', 'install', 'deploy', 'manage', 'analyze', 'evaluate',
            'assess', 'review', 'examine', 'investigate', 'research', 'study', 'explore'
        ]
        action_matches = sum(1 for indicator in action_indicators if indicator in content_lower)
        score += min(0.4, action_matches * 0.025)  # More generous scoring
        
        # Enhanced sequential indicators
        sequence_indicators = [
            'step', 'first', 'second', 'third', 'then', 'next', 'finally', 'procedure',
            'process', 'workflow', 'sequence', 'phase', 'stage', 'approach', 'method'
        ]
        sequence_matches = sum(1 for indicator in sequence_indicators if indicator in content_lower)
        score += min(0.3, sequence_matches * 0.03)
        
        # Expanded instructional language
        instruction_patterns = [
            'how to', 'follow these', 'ensure that', 'make sure', 'remember to', 'be sure to',
            'start by', 'begin with', 'consider', 'focus on', 'pay attention to', 'note that'
        ]
        instruction_matches = sum(1 for pattern in instruction_patterns if pattern in content_lower)
        score += min(0.25, instruction_matches * 0.04)
        
        # Persona-specific actionability enhancement
        persona_characteristics = self.universal_framework.persona_characteristics.get(persona, {})
        if persona_characteristics.get('action_orientation') == 'process-driven':
            process_indicators = ['workflow', 'procedure', 'protocol', 'guideline', 'framework']
            process_matches = sum(1 for indicator in process_indicators if indicator in content_lower)
            score += min(0.2, process_matches * 0.04)
        elif persona_characteristics.get('action_orientation') == 'learning-focused':
            learning_indicators = ['learn', 'understand', 'practice', 'exercise', 'example']
            learning_matches = sum(1 for indicator in learning_indicators if indicator in content_lower)
            score += min(0.2, learning_matches * 0.04)
        
        # Academic/research actionability for research personas
        if persona in [UniversalPersona.RESEARCHER, UniversalPersona.GRADUATE_RESEARCH_STUDENT, 
                      UniversalPersona.POSTDOCTORAL_RESEARCHER]:
            research_actions = ['investigate', 'analyze', 'examine', 'study', 'evaluate', 'assess']
            research_matches = sum(1 for action in research_actions if action in content_lower)
            score += min(0.2, research_matches * 0.035)
        
        return min(score, 1.0)
    
    def _calculate_enhanced_persona_fit(self, text: str, persona: UniversalPersona, 
                                      job_requirements: Dict) -> float:
        """Enhanced persona context fit with more inclusive matching"""
        
        characteristics = self.universal_framework.persona_characteristics.get(persona, {})
        
        score = 0.0
        
        # Primary focus alignment with partial matching
        primary_focus = characteristics.get('primary_focus', [])
        for focus in primary_focus:
            focus_terms = focus.replace('_', ' ').split()
            matches = sum(1 for term in focus_terms if len(term) > 3 and term in text)
            if matches > 0:
                score += min(0.2, matches * 0.05)  # More generous scoring
        
        # Secondary focus alignment
        secondary_focus = characteristics.get('secondary_focus', [])
        for focus in secondary_focus:
            focus_terms = focus.replace('_', ' ').split()
            matches = sum(1 for term in focus_terms if len(term) > 3 and term in text)
            if matches > 0:
                score += min(0.15, matches * 0.03)
        
        # Domain expertise alignment
        domain_expertise = characteristics.get('domain_expertise', [])
        domain_keywords = []
        for domain in domain_expertise:
            domain_keywords.extend(self._get_domain_keywords(domain))
        
        domain_matches = sum(1 for keyword in domain_keywords if keyword in text)
        score += min(0.2, domain_matches * 0.02)
        
        # Communication style alignment
        communication_style = characteristics.get('communication_style', 'neutral')
        style_indicators = self._get_communication_style_indicators(communication_style)
        style_matches = sum(1 for indicator in style_indicators if indicator in text)
        score += min(0.15, style_matches * 0.03)
        
        # Content length preference alignment
        content_length_pref = characteristics.get('content_length_preference', 'medium')
        content_length = len(text.split())
        length_score = self._calculate_length_preference_score(content_length, content_length_pref)
        score += length_score * 0.1
        
        return min(score, 1.0)
    
    def _get_domain_keywords(self, domain: str) -> List[str]:
        """Get keywords for specific domains"""
        
        domain_keywords_map = {
            'academic_research': ['research', 'academic', 'scholarly', 'literature', 'methodology', 'analysis'],
            'finance_banking': ['financial', 'investment', 'market', 'portfolio', 'risk', 'return'],
            'healthcare_medical': ['medical', 'clinical', 'patient', 'healthcare', 'treatment', 'therapy'],
            'technology_software': ['technology', 'software', 'system', 'development', 'technical', 'digital'],
            'business_operations': ['business', 'operational', 'management', 'strategic', 'process', 'efficiency'],
            'educational': ['educational', 'learning', 'teaching', 'curriculum', 'instruction', 'academic'],
            'pharmaceuticals': ['pharmaceutical', 'drug', 'therapeutic', 'clinical', 'regulatory', 'medicine'],
            'consulting': ['consulting', 'advisory', 'strategic', 'analysis', 'recommendation', 'solution']
        }
        
        return domain_keywords_map.get(domain, [])
    
    def _get_communication_style_indicators(self, style: str) -> List[str]:
        """Get indicators for communication style"""
        
        style_indicators = {
            'formal': ['pursuant', 'accordingly', 'furthermore', 'nevertheless', 'therefore'],
            'analytical': ['analysis', 'evaluate', 'assess', 'examine', 'investigate'],
            'technical': ['technical', 'system', 'implementation', 'specification', 'architecture'],
            'educational': ['understand', 'learn', 'explain', 'demonstrate', 'illustrate'],
            'scholarly': ['research', 'literature', 'methodology', 'findings', 'evidence'],
            'professional': ['professional', 'business', 'organizational', 'strategic', 'operational']
        }
        
        return style_indicators.get(style, ['approach', 'method', 'process', 'system'])
    
    def _calculate_length_preference_score(self, content_length: int, preference: str) -> float:
        """Calculate score based on content length preference"""
        
        length_ranges = {
            'short': (50, 300),
            'medium': (200, 800),
            'long': (500, 2000)
        }
        
        if preference not in length_ranges:
            return 0.5  # Neutral score
        
        min_len, max_len = length_ranges[preference]
        
        if min_len <= content_length <= max_len:
            return 1.0
        elif min_len * 0.7 <= content_length <= max_len * 1.3:
            return 0.7
        else:
            return 0.3
    
    def _calculate_enhanced_quality(self, title: str, content: str, persona: UniversalPersona) -> float:
        """Enhanced quality calculation with more balanced scoring"""
        
        score = 0.4  # Higher base score
        
        # Enhanced length quality with persona adaptation
        content_length = len(content)
        characteristics = self.universal_framework.persona_characteristics.get(persona, {})
        complexity_preference = characteristics.get('complexity_preference', 'intermediate')
        
        # More generous length ranges
        if complexity_preference == 'basic':
            optimal_range = (80, 1000)  # More generous
        elif complexity_preference == 'expert':
            optimal_range = (200, 3000)  # More generous
        else:
            optimal_range = (100, 1500)  # More generous
        
        if optimal_range[0] <= content_length <= optimal_range[1]:
            score += 0.2
        elif optimal_range[0] * 0.6 <= content_length <= optimal_range[1] * 1.5:
            score += 0.15
        elif content_length >= 50:  # Minimum acceptable length
            score += 0.1
        
        # Enhanced information density
        sentences = [s.strip() for s in re.split(r'[.!?]+', content) if s.strip()]
        if len(sentences) >= 2:  # Reduced from 3
            words_per_sentence = np.mean([len(s.split()) for s in sentences])
            if 6 <= words_per_sentence <= 25:  # More generous range
                score += 0.15
            elif 4 <= words_per_sentence <= 30:  # Even more generous
                score += 0.1
        
        # Enhanced content richness indicators
        has_numbers = bool(re.search(r'\d+', content))
        has_proper_nouns = bool(re.search(r'\b[A-Z][a-z]+\b', content))
        has_technical_terms = len([w for w in content.split() if len(w) > 7]) > 0
        has_specific_examples = bool(re.search(r'\b(?:example|instance|case|illustration|such as)\b', content.lower()))
        has_domain_terms = any(term in content.lower() for term in self._get_persona_domain_keywords(persona))
        
        richness_factors = [has_numbers, has_proper_nouns, has_technical_terms, has_specific_examples, has_domain_terms]
        richness_score = sum(richness_factors)
        score += min(0.2, richness_score * 0.04)
        
        # Enhanced title quality
        if len(title) > 5 and not title.lower().startswith(('overview', 'introduction', 'general', 'basic')):
            score += 0.1
        
        # Coherence indicators with more generous detection
        coherence_indicators = ['therefore', 'however', 'furthermore', 'consequently', 'additionally', 
                               'moreover', 'thus', 'hence', 'accordingly', 'specifically']
        coherence_count = sum(1 for indicator in coherence_indicators if indicator in content.lower())
        score += min(0.1, coherence_count * 0.02)
        
        return min(score, 1.0)
    
    def _calculate_enhanced_temporal_relevance(self, content: str, job_requirements: Dict) -> float:
        """Enhanced temporal relevance calculation"""
        
        content_lower = content.lower()
        
        # Current/modern indicators with expanded list
        current_indicators = [
            'current', 'latest', 'modern', 'recent', 'new', 'updated', 'contemporary',
            '2024', '2025', '2023', 'state-of-the-art', 'cutting-edge', 'advanced',
            'innovative', 'emerging', 'evolving', 'developing', 'trending'
        ]
        
        # Outdated indicators
        outdated_indicators = ['legacy', 'old', 'deprecated', 'obsolete', 'outdated', 'traditional']
        
        current_score = sum(1 for indicator in current_indicators if indicator in content_lower)
        outdated_penalty = sum(1 for indicator in outdated_indicators if indicator in content_lower)
        
        # Base temporal score with higher baseline
        temporal_score = 0.6  # Higher neutral baseline
        
        # Boost for current indicators
        temporal_score += min(0.3, current_score * 0.08)
        
        # Penalty for outdated indicators (less harsh)
        temporal_score -= min(0.2, outdated_penalty * 0.1)
        
        # Technology/methodology recency bonus
        modern_concepts = [
            'ai', 'machine learning', 'artificial intelligence', 'deep learning', 'neural network',
            'cloud', 'api', 'automation', 'digital', 'data science', 'analytics', 'algorithm'
        ]
        tech_score = sum(1 for term in modern_concepts if term in content_lower)
        temporal_score += min(0.2, tech_score * 0.04)
        
        # Academic currency indicators
        academic_currency = ['peer-reviewed', 'published', 'journal', 'conference', 'proceedings']
        academic_score = sum(1 for term in academic_currency if term in content_lower)
        temporal_score += min(0.15, academic_score * 0.05)
        
        return max(0.0, min(temporal_score, 1.0))
    
    def _calculate_enhanced_structural_coherence(self, content: str, persona: UniversalPersona) -> float:
        """Enhanced structural coherence calculation"""
        
        sentences = [s.strip() for s in re.split(r'[.!?]+', content) if s.strip()]
        
        if not sentences:
            return 0.0
        
        score = 0.0
        
        # Enhanced sentence length consistency
        sentence_lengths = [len(s.split()) for s in sentences]
        if sentence_lengths:
            avg_length = np.mean(sentence_lengths)
            
            # Persona-dependent optimal length
            characteristics = self.universal_framework.persona_characteristics.get(persona, {})
            if characteristics.get('communication_style') == 'technical':
                optimal_avg = 16
            elif characteristics.get('communication_style') == 'educational':
                optimal_avg = 12
            elif characteristics.get('communication_style') == 'scholarly':
                optimal_avg = 18
            else:
                optimal_avg = 14
            
            # More generous length scoring
            if 0.7 * optimal_avg <= avg_length <= 1.3 * optimal_avg:
                score += 0.4
            elif 0.5 * optimal_avg <= avg_length <= 1.5 * optimal_avg:
                score += 0.3
            else:
                score += 0.2
            
            # Consistency bonus (less harsh on variation)
            if sentence_lengths:
                std_length = np.std(sentence_lengths)
                consistency_score = max(0, 1 - (std_length / max(avg_length, 1)) * 0.5)
                score += consistency_score * 0.2
        
        # Enhanced logical flow indicators
        flow_indicators = [
            'first', 'second', 'third', 'then', 'next', 'finally', 'subsequently',
            'consequently', 'therefore', 'thus', 'hence', 'accordingly', 'in conclusion',
            'moreover', 'furthermore', 'additionally', 'however', 'nevertheless'
        ]
        flow_count = sum(1 for indicator in flow_indicators if indicator in content.lower())
        score += min(0.3, flow_count * 0.04)
        
        # Enhanced transition quality
        transitions = [
            'however', 'therefore', 'furthermore', 'additionally', 'moreover',
            'nevertheless', 'consequently', 'accordingly', 'specifically', 'particularly'
        ]
        transition_count = sum(1 for trans in transitions if trans in content.lower())
        score += min(0.1, transition_count * 0.025)
        
        return min(score, 1.0)
    
    def _calculate_enhanced_cross_domain_applicability(self, content: str, job_requirements: Dict, 
                                                     persona: UniversalPersona) -> float:
        """Enhanced cross-domain applicability calculation"""
        
        content_lower = content.lower()
        
        # Universal concepts that apply across domains
        universal_concepts = [
            'strategy', 'planning', 'analysis', 'implementation', 'optimization', 'evaluation',
            'communication', 'collaboration', 'problem-solving', 'decision-making', 'leadership',
            'management', 'development', 'improvement', 'innovation', 'efficiency', 'quality',
            'performance', 'methodology', 'framework', 'approach', 'process', 'system'
        ]
        
        # Domain-specific terms (moderate penalty for high specificity)
        highly_specific_terms = [
            'sql', 'python', 'java', 'javascript', 'legal precedent', 'clinical trial',
            'pharmaceutical', 'surgical', 'accounting principles', 'gaap', 'ifrs'
        ]
        
        universal_score = sum(1 for concept in universal_concepts if concept in content_lower)
        specific_penalty = sum(1 for term in highly_specific_terms if term in content_lower)
        
        # Base applicability with higher baseline
        applicability = 0.6
        
        # Boost for universal concepts
        applicability += min(0.35, universal_score * 0.03)
        
        # Moderate penalty for overly specific terms
        applicability -= min(0.2, specific_penalty * 0.08)
        
        # Persona-specific adjustments
        if persona in [UniversalPersona.CONSULTANT, UniversalPersona.MANAGEMENT_CONSULTANT, 
                      UniversalPersona.STRATEGY_CONSULTANT]:
            # Consultants benefit from cross-domain applicability
            applicability += 0.1
        elif persona in [UniversalPersona.STUDENT, UniversalPersona.UNDERGRADUATE_CHEMISTRY_STUDENT]:
            # Students benefit from broadly applicable content
            applicability += 0.05
        
        return max(0.0, min(applicability, 1.0))
    
    def _apply_persona_specific_boost(self, composite_score: float, section: Dict, 
                                    persona: UniversalPersona, job_requirements: Dict) -> float:
        """Apply persona-specific boosts to improve content selection"""
        
        content = section.get('content', '').lower()
        title = section.get('title', '').lower()
        combined = f"{title} {content}"
        
        boost = 0.0
        
        # Persona-specific content boosts
        if persona == UniversalPersona.INVESTMENT_ANALYST:
            financial_terms = ['financial', 'investment', 'market', 'analysis', 'valuation', 'portfolio']
            matches = sum(1 for term in financial_terms if term in combined)
            boost += min(0.15, matches * 0.03)
            
        elif persona == UniversalPersona.UNDERGRADUATE_CHEMISTRY_STUDENT:
            chemistry_terms = ['chemical', 'chemistry', 'molecular', 'compound', 'reaction', 'element']
            matches = sum(1 for term in chemistry_terms if term in combined)
            boost += min(0.15, matches * 0.03)
            
        elif persona in [UniversalPersona.RESEARCHER, UniversalPersona.GRADUATE_RESEARCH_STUDENT]:
            research_terms = ['research', 'study', 'analysis', 'methodology', 'literature', 'findings']
            matches = sum(1 for term in research_terms if term in combined)
            boost += min(0.12, matches * 0.025)
            
        elif persona == UniversalPersona.CLINICAL_RESEARCHER:
            clinical_terms = ['clinical', 'medical', 'patient', 'treatment', 'therapy', 'healthcare']
            matches = sum(1 for term in clinical_terms if term in combined)
            boost += min(0.15, matches * 0.03)
        
        # Length-based boost for content-hungry personas
        content_length = len(section.get('content', ''))
        if persona in [UniversalPersona.RESEARCHER, UniversalPersona.INVESTMENT_ANALYST, 
                      UniversalPersona.BIOTECH_ANALYST] and content_length > 500:
            boost += 0.05
        
        # Quality content boost for academic personas
        if persona in [UniversalPersona.POSTDOCTORAL_RESEARCHER, UniversalPersona.RESEARCHER]:
            if any(term in combined for term in ['peer-reviewed', 'published', 'journal', 'conference']):
                boost += 0.08
        
        return min(composite_score + boost, 1.0)
    
    def _determine_quality_tier(self, composite_score: float) -> str:
        """Determine quality tier for section"""
        
        if composite_score >= 0.8:
            return 'excellent'
        elif composite_score >= 0.6:
            return 'high'
        elif composite_score >= 0.4:
            return 'medium'
        elif composite_score >= 0.25:
            return 'acceptable'
        else:
            return 'low'
    
    def _categorize_content(self, section: Dict, persona: UniversalPersona) -> str:
        """Categorize content based on characteristics"""
        
        content = section.get('content', '').lower()
        title = section.get('title', '').lower()
        
        # Enhanced categorization
        if any(term in content for term in ['methodology', 'method', 'approach', 'framework']):
            return 'methodological'
        elif any(term in content for term in ['analysis', 'evaluate', 'assess', 'examine']):
            return 'analytical'
        elif any(term in content for term in ['step', 'process', 'procedure', 'workflow']):
            return 'procedural'
        elif any(term in content for term in ['concept', 'theory', 'principle', 'definition']):
            return 'conceptual'
        elif any(term in content for term in ['result', 'finding', 'conclusion', 'outcome']):
            return 'empirical'
        elif any(term in content for term in ['implementation', 'deployment', 'execution']):
            return 'practical'
        else:
            return 'general'
    
    def _apply_adaptive_weighting(self, dimension_scores: Dict[str, float], 
                                adaptive_weights: Dict[str, float]) -> Dict[str, float]:
        """Apply adaptive weighting to dimension scores"""
        
        weighted_scores = {}
        
        for dimension, score in dimension_scores.items():
            weight = adaptive_weights.get(dimension, 0.1)
            weighted_scores[dimension] = score * weight
        
        return weighted_scores
    
    def _generate_enhanced_explanation(self, dimension_scores: Dict[str, float],
                                     weighted_scores: Dict[str, float], 
                                     persona: UniversalPersona) -> str:
        """Generate enhanced ranking explanation"""
        
        # Find top contributing factors
        sorted_factors = sorted(weighted_scores.items(), key=lambda x: x[1], reverse=True)
        top_factors = sorted_factors[:3]
        
        # Enhanced explanations with persona context
        explanations = {
            'keyword_relevance': 'strong alignment with job requirements and domain terminology',
            'content_uniqueness': 'unique and distinctive content offering fresh perspectives',
            'actionability_score': 'highly practical and implementable guidance with clear steps',
            'persona_context_fit': f'excellent alignment with {persona.value.replace("_", " ")} expertise and needs',
            'quality_indicators': 'high-quality content with rich information and proper structure',
            'temporal_relevance': 'current and up-to-date information reflecting latest practices',
            'structural_coherence': 'well-organized and logically structured content flow',
            'cross_domain_applicability': 'broadly applicable concepts with versatile utility'
        }
        
        factor_explanations = []
        for factor, score in top_factors:
            if score > 0.03:  # Lower threshold for inclusion
                explanation = explanations.get(factor, factor.replace('_', ' '))
                factor_explanations.append(explanation)
        
        if factor_explanations:
            return f"Ranked highly due to: {', '.join(factor_explanations)}"
        else:
            return f"Moderate relevance for {persona.value.replace('_', ' ')} with balanced multi-dimensional scoring"
    
    def _calculate_multi_factor_confidence(self, dimension_scores: Dict[str, float], 
                                         weighted_scores: Dict[str, float]) -> float:
        """Calculate enhanced multi-factor confidence score"""
        
        if not dimension_scores:
            return 0.0
        
        scores = list(dimension_scores.values())
        weighted_values = list(weighted_scores.values())
        
        # Base confidence from mean scores
        mean_score = np.mean(scores)
        weighted_mean = np.mean(weighted_values)
        
        # Enhanced consistency factor (lower variance = higher confidence)
        score_variance = np.var(scores)
        consistency_factor = max(0, 1 - score_variance * 1.5)  # More generous
        
        # Coverage factor (how many dimensions contribute significantly)
        significant_dimensions = sum(1 for score in scores if score > 0.2)  # Lower threshold
        coverage_factor = min(1.0, significant_dimensions / len(scores))
        
        # Quality factor (higher scores = higher confidence)
        quality_factor = min(1.0, mean_score * 1.2)
        
        # Overall confidence with enhanced weighting
        confidence = (mean_score * 0.3 + 
                     weighted_mean * 0.25 + 
                     consistency_factor * 0.2 + 
                     coverage_factor * 0.15 +
                     quality_factor * 0.1)
        
        return max(0.0, min(confidence, 1.0))

# =============================================================================
# ENHANCED CONTENT SYNTHESIZER WITH ADVANCED ANTI-REPETITION
# =============================================================================

class EnhancedContentSynthesizer:
    """Enhanced content synthesizer with advanced anti-repetition and improved generation"""
    
    def __init__(self):
        self.anti_repetition_engine = AdvancedAntiRepetitionEngine()
        self.universal_framework = UniversalGenericFramework()
        
        # Enhanced synthesis strategies with more options
        self.synthesis_strategies = {
            'problem_solving': self._synthesize_problem_solving,
            'knowledge_building': self._synthesize_knowledge_building,
            'skill_development': self._synthesize_skill_development,
            'process_guidance': self._synthesize_process_guidance,
            'decision_support': self._synthesize_decision_support,
            'strategic_planning': self._synthesize_strategic_planning,
            'technical_implementation': self._synthesize_technical_implementation,
            'analytical_framework': self._synthesize_analytical_framework,
            'research_methodology': self._synthesize_research_methodology,
            'educational_content': self._synthesize_educational_content,
            'financial_analysis': self._synthesize_financial_analysis,
            'clinical_guidance': self._synthesize_clinical_guidance
        }
        
        # Enhanced narrative patterns with more variety
        self.narrative_patterns = {
            'sequential': ['initially', 'subsequently', 'then', 'following this', 'finally'],
            'causal': ['because', 'therefore', 'consequently', 'as a result', 'thus', 'hence'],
            'additive': ['furthermore', 'additionally', 'moreover', 'also', 'in addition', 'besides'],
            'contrastive': ['however', 'nevertheless', 'on the other hand', 'conversely', 'alternatively'],
            'explanatory': ['specifically', 'in particular', 'for example', 'namely', 'that is'],
            'conclusive': ['ultimately', 'in summary', 'overall', 'in conclusion', 'to summarize'],
            'comparative': ['similarly', 'likewise', 'in comparison', 'correspondingly'],
            'temporal': ['currently', 'previously', 'subsequently', 'meanwhile', 'simultaneously']
        }
        
        
        logger.info("🎨 Enhanced Content Synthesizer initialized with advanced capabilities")
    
        
    
    def synthesize_unique_content(self, content: str, job_requirements: Dict,
                                persona: UniversalPersona, section_context: Dict,
                                ranking_explanation: str, subsection_index: int = 0) -> str:
        """Enhanced unique content synthesis with improved algorithms"""
        
        if not content or len(content) < 50:
            return ""
        
        max_attempts = 8  # Increased attempts for better results
        best_content = ""
        best_uniqueness_score = 0.0
        
        for attempt in range(max_attempts):
            # Enhanced content generation with more strategies
            if attempt == 0:
                # First attempt: persona-optimized synthesis
                synthesized = self._synthesize_persona_optimized(
                    content, job_requirements, persona, section_context, ranking_explanation
                )
            elif attempt == 1:
                # Second attempt: domain-focused synthesis
                synthesized = self._synthesize_domain_focused(
                    content, job_requirements, persona, section_context, ranking_explanation
                )
            else:
                # Subsequent attempts: apply advanced variations
                synthesized = self._synthesize_with_advanced_variation(
                    content, job_requirements, persona, section_context, 
                    ranking_explanation, attempt
                )
            
            # Enhanced uniqueness validation
            uniqueness_result = self.anti_repetition_engine.validate_uniqueness(
                synthesized, subsection_index, section_context, job_requirements
            )
            
            # Track best result with enhanced criteria
            current_score = uniqueness_result['uniqueness_score']
            if current_score > best_uniqueness_score:
                best_uniqueness_score = current_score
                best_content = synthesized
            
            # Accept if sufficiently unique or high quality
            if uniqueness_result['is_unique'] or (current_score > 0.7 and len(synthesized) > 100):
                logger.info(f"✅ Quality content generated on attempt {attempt + 1} (uniqueness: {current_score:.3f})")
                return synthesized
            
            # Try variations if available
            if uniqueness_result['variations']:
                for i, variation in enumerate(uniqueness_result['variations']):
                    variation_result = self.anti_repetition_engine.validate_uniqueness(
                        variation, subsection_index, section_context, job_requirements
                    )
                    
                    if variation_result['is_unique'] or variation_result['uniqueness_score'] > 0.75:
                        logger.info(f"✅ Unique variation found on attempt {attempt + 1}, variation {i + 1}")
                        return variation
                    
                    if variation_result['uniqueness_score'] > best_uniqueness_score:
                        best_uniqueness_score = variation_result['uniqueness_score']
                        best_content = variation
        
        # Enhanced fallback with content improvement
        if best_content and best_uniqueness_score > 0.5:
            logger.info(f"⚠️ Using enhanced content with uniqueness score: {best_uniqueness_score:.3f}")
            return best_content
        else:
            logger.warning(f"⚠️ Using fallback synthesis for subsection {subsection_index}")
            return self._enhanced_fallback_synthesis(content, job_requirements, persona, section_context)
    
    def _synthesize_persona_optimized(self, content: str, job_requirements: Dict,
                                    persona: UniversalPersona, section_context: Dict,
                                    ranking_explanation: str) -> str:
        """Persona-optimized synthesis tailored to specific user types"""
        
        # Get persona characteristics
        characteristics = self.universal_framework.persona_characteristics.get(persona, {})
        
        # Determine optimal synthesis strategy
        strategy = self._determine_optimal_strategy(content, persona, job_requirements, characteristics)
        
        try:
            if strategy in self.synthesis_strategies:
                synthesized = self.synthesis_strategies[strategy](
                    content, job_requirements, persona, ranking_explanation, characteristics
                )
            else:
                synthesized = self._synthesize_adaptive_default(
                    content, job_requirements, persona, characteristics
                )
        except Exception as e:
            logger.warning(f"Persona-optimized synthesis failed: {e}, using adaptive fallback")
            synthesized = self._synthesize_adaptive_default(content, job_requirements, persona, characteristics)
        
        return self._enhance_with_persona_style(synthesized, persona, characteristics)
    
    def _synthesize_domain_focused(self, content: str, job_requirements: Dict,
                                 persona: UniversalPersona, section_context: Dict,
                                 ranking_explanation: str) -> str:
        """Domain-focused synthesis emphasizing subject matter expertise"""
        
        # Identify domain from persona
        characteristics = self.universal_framework.persona_characteristics.get(persona, {})
        domain_expertise = characteristics.get('domain_expertise', ['general'])
        
        # Extract domain-specific content
        domain_content = self._extract_domain_specific_content(content, domain_expertise, job_requirements)
        
        # Apply domain-specific framing
        domain_frame = self._generate_domain_frame(persona, domain_expertise[0] if domain_expertise else 'general')
        
        return f"{domain_frame}: {domain_content}"
    
    def _synthesize_with_advanced_variation(self, content: str, job_requirements: Dict,
                                          persona: UniversalPersona, section_context: Dict,
                                          ranking_explanation: str, variation_index: int) -> str:
        """Apply advanced variation techniques for uniqueness"""
        
        # Enhanced variation techniques
        variation_techniques = [
            self._apply_analytical_variation,
            self._apply_practical_variation,
            self._apply_conceptual_variation,
            self._apply_temporal_variation,
            self._apply_scope_variation,
            self._apply_audience_variation
        ]
        
        technique_index = (variation_index - 2) % len(variation_techniques)
        variation_technique = variation_techniques[technique_index]
        
        # Base synthesis
        base_synthesis = self._synthesize_persona_optimized(
            content, job_requirements, persona, section_context, ranking_explanation
        )
        
        # Apply variation technique
        varied_content = variation_technique(
            base_synthesis, content, job_requirements, persona, section_context
        )
        
        return varied_content
    
    def _determine_optimal_strategy(self, content: str, persona: UniversalPersona, 
                                  job_requirements: Dict, characteristics: Dict) -> str:
        """Determine optimal synthesis strategy with enhanced logic"""
        
        content_lower = content.lower()
        
        # Enhanced strategy mapping based on multiple factors
        if persona == UniversalPersona.INVESTMENT_ANALYST:
            if any(term in content_lower for term in ['analysis', 'evaluate', 'assess']):
                return 'financial_analysis'
            else:
                return 'analytical_framework'
        
        elif persona == UniversalPersona.UNDERGRADUATE_CHEMISTRY_STUDENT:
            if any(term in content_lower for term in ['learn', 'understand', 'practice']):
                return 'educational_content' 
            else:
                return 'skill_development'
        
        elif persona in [UniversalPersona.RESEARCHER, UniversalPersona.GRADUATE_RESEARCH_STUDENT, 
                        UniversalPersona.POSTDOCTORAL_RESEARCHER]:
            if any(term in content_lower for term in ['methodology', 'method', 'approach']):
                return 'research_methodology'
            else:
                return 'knowledge_building'
        
        elif persona == UniversalPersona.CLINICAL_RESEARCHER:
            if any(term in content_lower for term in ['clinical', 'patient', 'treatment']):
                return 'clinical_guidance'
            else:
                return 'research_methodology'
        
        elif persona in [UniversalPersona.MANAGEMENT_CONSULTANT, UniversalPersona.STRATEGY_CONSULTANT]:
            if any(term in content_lower for term in ['strategy', 'strategic', 'plan']):
                return 'strategic_planning'
            else:
                return 'analytical_framework'
        
        # Default strategy based on content patterns
        elif any(term in content_lower for term in ['step', 'process', 'procedure']):
            return 'process_guidance'
        elif any(term in content_lower for term in ['analysis', 'evaluate', 'assess']):
            return 'decision_support'
        elif any(term in content_lower for term in ['learn', 'understand', 'practice']):
            return 'skill_development'
        else:
            return 'problem_solving'
    
    # Enhanced synthesis strategy implementations
    def _synthesize_research_methodology(self, content: str, job_requirements: Dict,
                                       persona: UniversalPersona, explanation: str, 
                                       characteristics: Dict) -> str:
        """Research methodology synthesis for academic personas"""
        
        primary_theme = self._safe_get_first_item(job_requirements, 'key_themes', 
                                                ['research objectives', 'investigation goals'])
        
        opening = f"For comprehensive research methodology addressing {primary_theme}"
        key_content = self._extract_methodological_content(content, job_requirements)
        
        return f"{opening}: {key_content}"
    
    def _synthesize_educational_content(self, content: str, job_requirements: Dict,
                                      persona: UniversalPersona, explanation: str,
                                      characteristics: Dict) -> str:
        """Educational content synthesis for learning-focused personas"""
        
        learning_objective = self._safe_get_first_item(job_requirements, 'success_keywords',
                                                     ['key concepts', 'fundamental principles'])
        
        opening = f"To effectively learn and understand {learning_objective}"
        key_content = self._extract_educational_content(content, job_requirements)
        
        return f"{opening}: {key_content}"
    
    def _synthesize_financial_analysis(self, content: str, job_requirements: Dict,
                                     persona: UniversalPersona, explanation: str,
                                     characteristics: Dict) -> str:
        """Financial analysis synthesis for finance professionals"""
        
        analysis_focus = self._safe_get_first_item(job_requirements, 'target_objects',
                                                 ['investment opportunities', 'financial metrics'])
        
        opening = f"For comprehensive financial analysis of {analysis_focus}"
        key_content = self._extract_analytical_content(content, job_requirements)
        
        return f"{opening}: {key_content}"
    
    def _synthesize_clinical_guidance(self, content: str, job_requirements: Dict,
                                    persona: UniversalPersona, explanation: str,
                                    characteristics: Dict) -> str:
        """Clinical guidance synthesis for medical professionals"""
        
        clinical_objective = self._safe_get_first_item(job_requirements, 'key_themes',
                                                     ['clinical outcomes', 'patient care'])
        
        opening = f"For evidence-based clinical approach to {clinical_objective}"
        key_content = self._extract_clinical_content(content, job_requirements)
        
        return f"{opening}: {key_content}"
    
    # Enhanced content extraction methods
    def _extract_methodological_content(self, content: str, job_requirements: Dict) -> str:
        """Extract methodology-focused content"""
        
        return self._extract_relevant_sentences(
            content, job_requirements, max_length=450,
            prefer_patterns=['methodology', 'method', 'approach', 'framework', 'technique', 'procedure'],
            boost_patterns=['systematic', 'comprehensive', 'rigorous', 'evidence-based']
        )
    
    def _extract_educational_content(self, content: str, job_requirements: Dict) -> str:
        """Extract education-focused content"""
        
        return self._extract_relevant_sentences(
            content, job_requirements, max_length=400,
            prefer_patterns=['understand', 'learn', 'concept', 'principle', 'fundamental', 'theory'],
            boost_patterns=['example', 'practice', 'exercise', 'demonstration']
        )
    
    def _extract_analytical_content(self, content: str, job_requirements: Dict) -> str:
        """Extract analysis-focused content"""
        
        return self._extract_relevant_sentences(
            content, job_requirements, max_length=450,
            prefer_patterns=['analysis', 'evaluate', 'assess', 'examine', 'investigate', 'measure'],
            boost_patterns=['data', 'metrics', 'performance', 'results', 'findings']
        )
    
    def _extract_clinical_content(self, content: str, job_requirements: Dict) -> str:
        """Extract clinical-focused content"""
        
        return self._extract_relevant_sentences(
            content, job_requirements, max_length=400,
            prefer_patterns=['clinical', 'patient', 'treatment', 'therapy', 'medical', 'healthcare'],
            boost_patterns=['evidence', 'outcome', 'effectiveness', 'safety', 'protocol']
        )
    
    def _extract_domain_specific_content(self, content: str, domain_expertise: List[str], 
                                       job_requirements: Dict) -> str:
        """Extract content specific to domain expertise"""
        
        domain_keywords = []
        for domain in domain_expertise:
            if domain in ['finance_banking', 'investment']:
                domain_keywords.extend(['financial', 'investment', 'market', 'portfolio', 'risk', 'return'])
            elif domain in ['academic_research', 'research']:
                domain_keywords.extend(['research', 'study', 'analysis', 'methodology', 'literature'])
            elif domain in ['healthcare_medical', 'clinical']:
                domain_keywords.extend(['clinical', 'medical', 'patient', 'treatment', 'healthcare'])
            elif domain in ['technology_software', 'technical']:
                domain_keywords.extend(['technical', 'system', 'implementation', 'development'])
        
        return self._extract_relevant_sentences(
            content, job_requirements, max_length=420,
            prefer_patterns=domain_keywords[:10],
            boost_patterns=job_requirements.get('success_keywords', [])[:5]
        )
    
    def _generate_domain_frame(self, persona: UniversalPersona, domain: str) -> str:
        """Generate domain-specific framing"""
        
        domain_frames = {
            'finance_banking': "For comprehensive financial evaluation",
            'academic_research': "For rigorous academic investigation",
            'healthcare_medical': "For evidence-based clinical approach",
            'technology_software': "For systematic technical implementation",
            'business_operations': "For strategic business optimization",
            'consulting': "For professional advisory framework"
        }
        
        return domain_frames.get(domain, "For professional implementation")
    
    def _enhance_with_persona_style(self, content: str, persona: UniversalPersona, 
                                  characteristics: Dict) -> str:
        """Enhance content with persona-specific style"""
        
        communication_style = characteristics.get('communication_style', 'professional')
        
        if communication_style == 'scholarly':
            # Add academic rigor
            if not any(term in content.lower() for term in ['research', 'analysis', 'evidence']):
                content = content.replace('To ', 'To systematically ')
        elif communication_style == 'technical':
            # Add technical precision
            if not any(term in content.lower() for term in ['system', 'implementation', 'specification']):
                content = content.replace('approach', 'technical approach')
        elif communication_style == 'educational':
            # Add learning support
            if not any(term in content.lower() for term in ['understand', 'learn', 'practice']):
                content = content.replace('requires', 'requires understanding of')
        
        return content
    
    # Advanced variation techniques
    def _apply_analytical_variation(self, base_content: str, original_content: str,
                                  job_requirements: Dict, persona: UniversalPersona,
                                  section_context: Dict) -> str:
        """Apply analytical perspective variation"""
        
        analytical_frames = [
            "Through systematic analysis",
            "Via comprehensive evaluation",
            "Using analytical methodology",
            "Through evidence-based assessment",
            "Via structured examination"
        ]
        
        subsection_index = section_context.get('position', 0)
        frame = analytical_frames[subsection_index % len(analytical_frames)]
        
        if ':' in base_content:
            _, main_content = base_content.split(':', 1)
            return f"{frame}:{main_content}"
        
        return f"{frame}: {base_content}"
    
    def _apply_practical_variation(self, base_content: str, original_content: str,
                                 job_requirements: Dict, persona: UniversalPersona,
                                 section_context: Dict) -> str:
        """Apply practical application variation"""
        
        practical_frames = [
            "For practical implementation",
            "Through hands-on application",
            "Via real-world implementation",
            "For operational deployment",
            "Through applied methodology"
        ]
        
        subsection_index = section_context.get('position', 0)
        frame = practical_frames[subsection_index % len(practical_frames)]
        
        if ':' in base_content:
            _, main_content = base_content.split(':', 1)
            return f"{frame}:{main_content}"
        
        return f"{frame}: {base_content}"
    
    def _apply_conceptual_variation(self, base_content: str, original_content: str,
                                  job_requirements: Dict, persona: UniversalPersona,
                                  section_context: Dict) -> str:
        """Apply conceptual framework variation"""
        
        conceptual_frames = [
            "From conceptual perspective",
            "Through theoretical framework",
            "Via foundational understanding",
            "Using conceptual approach",
            "Through theoretical analysis"
        ]
        
        subsection_index = section_context.get('position', 0)
        frame = conceptual_frames[subsection_index % len(conceptual_frames)]
        
        if ':' in base_content:
            _, main_content = base_content.split(':', 1)
            return f"{frame}:{main_content}"
        
        return f"{frame}: {base_content}"
    
    def _apply_temporal_variation(self, base_content: str, original_content: str,
                                job_requirements: Dict, persona: UniversalPersona,
                                section_context: Dict) -> str:
        """Apply temporal perspective variation"""
        
        temporal_frames = [
            "For current implementation",
            "For future-oriented development",
            "For immediate application",
            "For long-term strategic approach",
            "For progressive implementation"
        ]
        
        subsection_index = section_context.get('position', 0)
        frame = temporal_frames[subsection_index % len(temporal_frames)]
        
        if ':' in base_content:
            _, main_content = base_content.split(':', 1)
            return f"{frame}:{main_content}"
        
        return f"{frame}: {base_content}"
    
    def _apply_scope_variation(self, base_content: str, original_content: str,
                             job_requirements: Dict, persona: UniversalPersona,
                             section_context: Dict) -> str:
        """Apply scope perspective variation"""
        
        scope_frames = [
            "For comprehensive coverage",
            "For focused implementation",
            "For targeted approach",
            "For broad-based strategy",
            "For integrated methodology"
        ]
        
        subsection_index = section_context.get('position', 0)
        frame = scope_frames[subsection_index % len(scope_frames)]
        
        if ':' in base_content:
            _, main_content = base_content.split(':', 1)
            return f"{frame}:{main_content}"
        
        return f"{frame}: {base_content}"
    
    def _apply_audience_variation(self, base_content: str, original_content: str,
                                job_requirements: Dict, persona: UniversalPersona,
                                section_context: Dict) -> str:
        """Apply audience-specific variation"""
        
        characteristics = self.universal_framework.persona_characteristics.get(persona, {})
        target_audience = characteristics.get('target_audience', 'professionals')
        
        audience_frames = {
            'researchers': "For research community",
            'students': "For academic learning",
            'professionals': "For professional practice",
            'analysts': "For analytical evaluation",
            'practitioners': "For practical application"
        }
        
        frame = audience_frames.get(target_audience, "For professional implementation")
        
        if ':' in base_content:
            _, main_content = base_content.split(':', 1)
            return f"{frame}:{main_content}"
        
        return f"{frame}: {base_content}"
    
    def _extract_relevant_sentences(self, content: str, job_requirements: Dict,
                              max_length: int = 400, prefer_patterns: List[str] = None,
                              boost_patterns: List[str] = None) -> str:
        """Enhanced relevant sentence extraction with better coherence"""
    
        # Clean the content first
        content = re.sub(r'\s+', ' ', content.strip())  # Normalize whitespace
        content = re.sub(r'([a-z])([A-Z])', r'\1. \2', content)  # Add periods between sentences
    
        sentences = [s.strip() for s in re.split(r'[.!?]+', content) 
                    if s.strip() and len(s.strip()) > 20 and len(s.split()) >= 4]
    
        if not sentences:
            return content[:max_length] if content else "Relevant content for analysis."
    
        # Score sentences for relevance and coherence
        scored_sentences = []
        success_keywords = job_requirements.get('success_keywords', [])
        key_themes = job_requirements.get('key_themes', [])
    
        for sentence in sentences:
            score = 0
            sentence_lower = sentence.lower()
            sentence_words = sentence.split()
        
            # Keyword relevance
            for keyword in success_keywords[:10]:  # Limit to top keywords
                if keyword and keyword.lower() in sentence_lower:
                    score += 2.0
        
            # Theme relevance  
            for theme in key_themes[:8]:  # Limit to top themes
                if theme and theme.lower() in sentence_lower:
                    score += 1.5
        
            # Sentence quality factors
            if 8 <= len(sentence_words) <= 25:  # Good length
                score += 1.0
        
            # Avoid fragmented text
            if not re.search(r'^[a-z]', sentence) and not sentence.startswith('•'):
                score += 0.5
            
            # Prefer complete thoughts
            if sentence.count(',') <= 2:  # Not overly complex
                score += 0.3
            
            scored_sentences.append((sentence, score))
    
        # Sort by score and select best sentences
        scored_sentences.sort(key=lambda x: x[1], reverse=True)
    
        selected_sentences = []
        total_length = 0
    
        for sentence, score in scored_sentences:
            if total_length + len(sentence) <= max_length and len(selected_sentences) < 3:
                selected_sentences.append(sentence)
                total_length += len(sentence)
    
        if selected_sentences:
            result = '. '.join(selected_sentences)
            if not result.endswith('.'):
                result += '.'
            return result
        else:
            return content[:max_length]

    
    def _enhanced_fallback_synthesis(self, content: str, job_requirements: Dict, 
                                   persona: UniversalPersona, section_context: Dict) -> str:
        """Enhanced fallback synthesis with better content generation"""
        
        action_verbs = job_requirements.get('action_verbs', ['implement'])
        target_objects = job_requirements.get('target_objects', ['solutions'])
        key_themes = job_requirements.get('key_themes', ['objectives'])
        
        # Enhanced fallback strategy selection
        if persona in [UniversalPersona.RESEARCHER, UniversalPersona.GRADUATE_RESEARCH_STUDENT]:
            opening = f"For comprehensive investigation of {key_themes[0] if key_themes else 'research objectives'}"
        elif persona == UniversalPersona.INVESTMENT_ANALYST:
            opening = f"For thorough financial analysis of {target_objects[0] if target_objects else 'investment opportunities'}"
        elif persona == UniversalPersona.UNDERGRADUATE_CHEMISTRY_STUDENT:
            opening = f"To effectively understand {key_themes[0] if key_themes else 'chemical concepts'}"
        else:
            primary_action = action_verbs[0] if action_verbs else 'address'
            primary_object = target_objects[0] if target_objects else 'requirements'
            opening = f"To systematically {primary_action} {primary_object}"
        
        # Enhanced content extraction for fallback
        sentences = [s.strip() for s in re.split(r'[.!?]+', content) 
                    if s.strip() and len(s.strip()) > 20]
        
        if sentences:
            # Score sentences for fallback
            sentence_scores = []
            for sentence in sentences:
                score = len([kw for kw in (key_themes + action_verbs + target_objects) 
                           if kw and kw.lower() in sentence.lower()])
                sentence_scores.append((sentence, score))
            
            # Select best sentences
            sentence_scores.sort(key=lambda x: x[1], reverse=True)
            selected = [s for s, score in sentence_scores[:3]]
            main_content = '. '.join(selected)
        else:
            main_content = content[:350] if content else "relevant content for your specific requirements"
        
        return f"{opening}: {main_content}."
    
    # Add these methods to the EnhancedContentSynthesizer class

    def _synthesize_problem_solving(self, content: str, job_requirements: Dict,
                                   persona: UniversalPersona, explanation: str, 
                                   characteristics: Dict) -> str:
        """Problem-solving synthesis for analytical approaches"""
    
        primary_action = self._safe_get_first_item(job_requirements, 'action_verbs', 
                                                  ['solve', 'address'])
        primary_object = self._safe_get_first_item(job_requirements, 'target_objects',
                                                  ['problems', 'challenges'])
    
        opening = f"To systematically {primary_action} {primary_object}"
        key_content = self._extract_relevant_sentences(content, job_requirements, max_length=400)
    
        return f"{opening}: {key_content}"

    def _synthesize_knowledge_building(self, content: str, job_requirements: Dict,
                                      persona: UniversalPersona, explanation: str,
                                      characteristics: Dict) -> str:
        """Knowledge-building synthesis for educational and research contexts"""
    
        primary_theme = self._safe_get_first_item(job_requirements, 'key_themes',
                                                 ['knowledge', 'understanding'])
    
        opening = f"For comprehensive understanding of {primary_theme}"
        key_content = self._extract_relevant_sentences(content, job_requirements, max_length=420)
    
        return f"{opening}: {key_content}"

    def _synthesize_skill_development(self, content: str, job_requirements: Dict,
                                     persona: UniversalPersona, explanation: str,
                                     characteristics: Dict) -> str:
        """Skill development synthesis for capability building"""
    
        primary_skill = self._safe_get_first_item(job_requirements, 'target_objects',
                                                 ['skills', 'capabilities'])
    
        opening = f"For effective development of {primary_skill}"
        key_content = self._extract_relevant_sentences(content, job_requirements, max_length=380)
    
        return f"{opening}: {key_content}"

    def _synthesize_process_guidance(self, content: str, job_requirements: Dict,
                                    persona: UniversalPersona, explanation: str,
                                    characteristics: Dict) -> str:
        """Process guidance synthesis for procedural approaches"""
    
        primary_process = self._safe_get_first_item(job_requirements, 'target_objects',
                                                   ['processes', 'procedures'])
    
        opening = f"For systematic implementation of {primary_process}"
        key_content = self._extract_relevant_sentences(content, job_requirements, max_length=400)
    
        return f"{opening}: {key_content}"

    def _synthesize_decision_support(self, content: str, job_requirements: Dict,
                                persona: UniversalPersona, explanation: str,
                                characteristics: Dict) -> str:
        """Decision support synthesis for analytical decision-making"""
    
        decision_context = self._safe_get_first_item(job_requirements, 'key_themes',
                                                    ['decisions', 'choices'])

        opening = f"For informed decision-making regarding {decision_context}"
        key_content = self._extract_relevant_sentences(content, job_requirements, max_length=420)
    
        return f"{opening}: {key_content}"

    def _synthesize_strategic_planning(self, content: str, job_requirements: Dict,
                                      persona: UniversalPersona, explanation: str,
                                      characteristics: Dict) -> str:
        """Strategic planning synthesis for high-level planning"""
    
        strategic_focus = self._safe_get_first_item(job_requirements, 'key_themes',
                                                   ['strategy', 'planning'])
    
        opening = f"For strategic planning of {strategic_focus}"
        key_content = self._extract_relevant_sentences(content, job_requirements, max_length=450)
    
        return f"{opening}: {key_content}"

    def _synthesize_technical_implementation(self, content: str, job_requirements: Dict,
                                        persona: UniversalPersona, explanation: str,
                                        characteristics: Dict) -> str:
        """Technical implementation synthesis for technical contexts"""
    
        technical_focus = self._safe_get_first_item(job_requirements, 'target_objects',
                                                   ['systems', 'solutions'])
    
        opening = f"For technical implementation of {technical_focus}"
        key_content = self._extract_relevant_sentences(content, job_requirements, max_length=400)
    
        return f"{opening}: {key_content}"

    def _synthesize_analytical_framework(self, content: str, job_requirements: Dict,
                                        persona: UniversalPersona, explanation: str,
                                        characteristics: Dict) -> str:
        """Analytical framework synthesis for structured analysis"""
    
        analysis_focus = self._safe_get_first_item(job_requirements, 'target_objects',
                                                  ['analysis', 'evaluation'])
    
        opening = f"For comprehensive analytical framework addressing {analysis_focus}"
        key_content = self._extract_relevant_sentences(content, job_requirements, max_length=430)
    
        return f"{opening}: {key_content}"

    
    def _synthesize_adaptive_default(self, content: str, job_requirements: Dict, 
                                   persona: UniversalPersona, characteristics: Dict) -> str:
        """Adaptive default synthesis based on persona characteristics"""
        
        # Get persona-specific preferences
        action_orientation = characteristics.get('action_orientation', 'solution-focused')
        complexity_preference = characteristics.get('complexity_preference', 'intermediate')
        communication_style = characteristics.get('communication_style', 'professional')
        
        # Enhanced opening generation based on characteristics
        if action_orientation == 'learning-focused':
            opening_template = "To effectively learn and apply {}"
        elif action_orientation == 'data-driven':
            opening_template = "For comprehensive analysis of {}"
        elif action_orientation == 'process-driven':
            opening_template = "For systematic implementation of {}"
        elif action_orientation == 'inquiry-driven':
            opening_template = "To thoroughly investigate {}"
        else:
            opening_template = "To effectively address {}"
        
        # Determine focus object
        key_themes = job_requirements.get('key_themes', [])
        target_objects = job_requirements.get('target_objects', [])
        success_keywords = job_requirements.get('success_keywords', [])
        
        focus_object = (key_themes[0] if key_themes else 
                       target_objects[0] if target_objects else
                       success_keywords[0] if success_keywords else 
                       'your objectives')
        
        opening = opening_template.format(focus_object)
        
        # Enhanced content extraction based on complexity preference
        if complexity_preference == 'expert':
            main_content = self._extract_relevant_sentences(content, job_requirements, max_length=500)
        elif complexity_preference == 'basic':
            main_content = self._extract_relevant_sentences(content, job_requirements, max_length=300)
        else:
            main_content = self._extract_relevant_sentences(content, job_requirements, max_length=400)
        
        return f"{opening}: {main_content}"
    
    def _safe_get_first_item(self, job_requirements: Dict, key: str, default_list: List[str]) -> str:
        """Safely get first item with enhanced fallback"""
        
        items = job_requirements.get(key, [])
        if items and len(items) > 0 and items[0]:
            return items[0]
        elif default_list and len(default_list) > 0:
            return default_list[0]
        else:
            return 'content objectives'
    
    def get_synthesis_statistics(self) -> Dict:
        """Enhanced synthesis statistics"""
        
        anti_rep_stats = self.anti_repetition_engine.get_generation_statistics()
        
        return {
            'anti_repetition_stats': anti_rep_stats,
            'available_strategies': len(self.synthesis_strategies),
            'narrative_patterns': len(self.narrative_patterns),
            'synthesis_success_rate': anti_rep_stats.get('diversity_score', 0.0),
            'content_variety_score': min(1.0, len(self.synthesis_strategies) / 12.0)
        }
    
    def reset_synthesis_session(self):
        """Enhanced synthesis session reset"""
        
        self.anti_repetition_engine.reset_session()
        logger.info("🎨 Enhanced content synthesizer session reset completed")

# =============================================================================
# ENHANCED UNIVERSAL OFFLINE ANALYZER WITH IMPROVED THRESHOLDS
# =============================================================================

class EnhancedUniversalOfflineAnalyzer:
    """Enhanced offline analyzer with improved thresholds and comprehensive capabilities"""
    
    def __init__(self):
        # Initialize enhanced components
        self.universal_framework = UniversalGenericFramework()
        self.content_synthesizer = EnhancedContentSynthesizer()
        self.multi_ranker = EnhancedMultiDimensionalRanker()
        
        # Enhanced content type patterns with more generous matching
        self.universal_content_types = {
            'methodology': {
                'patterns': ['methodology', 'method', 'approach', 'framework', 'procedure', 'protocol', 'technique'],
                'persona_weights': {
                    UniversalPersona.RESEARCHER: 1.0,
                    UniversalPersona.GRADUATE_RESEARCH_STUDENT: 0.9,
                    UniversalPersona.POSTDOCTORAL_RESEARCHER: 1.0,
                    UniversalPersona.CLINICAL_RESEARCHER: 0.8,
                    UniversalPersona.STUDENT: 0.6,
                    UniversalPersona.BUSINESS_ANALYST: 0.7
                }
            },
            'analysis': {
                'patterns': ['analysis', 'analyze', 'evaluate', 'assess', 'examine', 'review', 'investigation'],
                'persona_weights': {
                    UniversalPersona.BUSINESS_ANALYST: 1.0,
                    UniversalPersona.INVESTMENT_ANALYST: 1.0,
                    UniversalPersona.BIOTECH_ANALYST: 1.0,
                    UniversalPersona.QUANTITATIVE_ANALYST: 1.0,
                    UniversalPersona.RISK_ANALYST: 0.9,
                    UniversalPersona.RESEARCHER: 0.8,
                    UniversalPersona.MARKET_RESEARCHER: 0.9
                }
            },
            'implementation': {
                'patterns': ['implementation', 'implement', 'deployment', 'deploy', 'execution', 'setup', 'configuration'],
                'persona_weights': {
                    UniversalPersona.IT_PROFESSIONAL: 1.0,
                    UniversalPersona.ENGINEER: 0.9,
                    UniversalPersona.PROJECT_MANAGER: 0.8,
                    UniversalPersona.OPERATIONS_MANAGER: 0.8,
                    UniversalPersona.CONSULTANT: 0.7
                }
            },
            'educational': {
                'patterns': ['learn', 'teach', 'understand', 'concept', 'theory', 'principle', 'tutorial', 'guide'],
                'persona_weights': {
                    UniversalPersona.STUDENT: 1.0,
                    UniversalPersona.UNDERGRADUATE_CHEMISTRY_STUDENT: 1.0,
                    UniversalPersona.GRADUATE_RESEARCH_STUDENT: 0.8,
                    UniversalPersona.TEACHER: 1.0,
                    UniversalPersona.ACADEMIC_ADVISOR: 0.9,
                    UniversalPersona.CURRICULUM_DEVELOPER: 0.9
                }
            },
            'financial': {
                'patterns': ['financial', 'investment', 'portfolio', 'market', 'valuation', 'risk', 'return'],
                'persona_weights': {
                    UniversalPersona.INVESTMENT_ANALYST: 1.0,
                    UniversalPersona.FINANCIAL_ADVISOR: 1.0,
                    UniversalPersona.PORTFOLIO_MANAGER: 1.0,
                    UniversalPersona.HEDGE_FUND_MANAGER: 1.0,
                    UniversalPersona.VENTURE_CAPITALIST: 0.9,
                    UniversalPersona.RISK_ANALYST: 0.8
                }
            },
            'clinical': {
                'patterns': ['clinical', 'medical', 'patient', 'treatment', 'therapy', 'healthcare', 'diagnosis'],
                'persona_weights': {
                    UniversalPersona.CLINICAL_RESEARCHER: 1.0,
                    UniversalPersona.DOCTOR: 1.0,
                    UniversalPersona.PHARMACEUTICAL_SCIENTIST: 0.9,
                    UniversalPersona.BIOTECH_ANALYST: 0.7
                }
            },
            'research': {
                'patterns': ['research', 'study', 'investigation', 'literature', 'findings', 'evidence', 'data'],
                'persona_weights': {
                    UniversalPersona.RESEARCHER: 1.0,
                    UniversalPersona.POSTDOCTORAL_RESEARCHER: 1.0,
                    UniversalPersona.GRADUATE_RESEARCH_STUDENT: 0.9,
                    UniversalPersona.CLINICAL_RESEARCHER: 0.8,
                    UniversalPersona.MARKET_RESEARCHER: 0.7
                }
            },
            'strategic': {
                'patterns': ['strategy', 'strategic', 'planning', 'vision', 'roadmap', 'objectives', 'goals'],
                'persona_weights': {
                    UniversalPersona.STRATEGY_CONSULTANT: 1.0,
                    UniversalPersona.MANAGEMENT_CONSULTANT: 0.9,
                    UniversalPersona.VENTURE_CAPITALIST: 0.8,
                    UniversalPersona.ENTREPRENEUR: 0.7
                }
            },
            'regulatory': {
                'patterns': ['regulatory', 'compliance', 'policy', 'governance', 'audit', 'legal', 'standards'],
                'persona_weights': {
                    UniversalPersona.COMPLIANCE_OFFICER: 1.0,
                    UniversalPersona.REGULATORY_AFFAIRS_SPECIALIST: 1.0,
                    UniversalPersona.LAWYER: 0.9,
                    UniversalPersona.AUDIT_SPECIALIST: 0.9,
                    UniversalPersona.RISK_ANALYST: 0.7
                }
            },
            'technical': {
                'patterns': ['technical', 'system', 'architecture', 'development', 'engineering', 'specification'],
                'persona_weights': {
                    UniversalPersona.IT_PROFESSIONAL: 1.0,
                    UniversalPersona.ENGINEER: 1.0,
                    UniversalPersona.TECHNICAL_WRITER: 0.9,
                    UniversalPersona.QUANTITATIVE_ANALYST: 0.7
                }
            }
        }
        
        # More lenient quality thresholds for better content selection
        self.enhanced_quality_thresholds = {
            'minimum_composite_relevance': 0.20,     # Reduced from 0.4
            'minimum_content_length': 60,            # Reduced from 100
            'maximum_content_length': 10000,         # Increased from 5000
            'minimum_uniqueness_score': 0.15,        # Reduced from 0.3
            'quality_validation_threshold': 0.25,    # Reduced from 0.5
            'persona_fit_threshold': 0.15,           # Reduced from 0.3
            'actionability_threshold': 0.10,         # Reduced from 0.2
            'diversity_boost_factor': 0.05           # New factor for diversity
        }
        
        logger.info("🚀 Enhanced Universal Offline Analyzer initialized")
        logger.info("   🎯 Improved thresholds for better content selection")
        logger.info("   🌐 30+ persona types supported")
        logger.info("   🔄 Advanced anti-repetition engine enabled")
        logger.info("   📊 Enhanced multi-dimensional ranking active")
        
    # Add these methods to the EnhancedContentSynthesizer class

    def _synthesize_problem_solving(self, content: str, job_requirements: Dict,
                                   persona: UniversalPersona, explanation: str, 
                                   characteristics: Dict) -> str:
        """Problem-solving synthesis for analytical approaches"""
        primary_action = self._safe_get_first_item(job_requirements, 'action_verbs', ['solve', 'address'])
        primary_object = self._safe_get_first_item(job_requirements, 'target_objects', ['problems', 'challenges'])
        opening = f"To systematically {primary_action} {primary_object}"
        key_content = self._extract_relevant_sentences(content, job_requirements, max_length=400)
        return f"{opening}: {key_content}"

    def _synthesize_knowledge_building(self, content: str, job_requirements: Dict,
                                      persona: UniversalPersona, explanation: str,
                                      characteristics: Dict) -> str:
        """Knowledge-building synthesis for educational and research contexts"""
        primary_theme = self._safe_get_first_item(job_requirements, 'key_themes', ['knowledge', 'understanding'])
        opening = f"For comprehensive understanding of {primary_theme}"
        key_content = self._extract_relevant_sentences(content, job_requirements, max_length=420)
        return f"{opening}: {key_content}"

    def _synthesize_skill_development(self, content: str, job_requirements: Dict,
                                     persona: UniversalPersona, explanation: str,
                                     characteristics: Dict) -> str:
        """Skill development synthesis for capability building"""
        primary_skill = self._safe_get_first_item(job_requirements, 'target_objects', ['skills', 'capabilities'])
        opening = f"For effective development of {primary_skill}"
        key_content = self._extract_relevant_sentences(content, job_requirements, max_length=380)
        return f"{opening}: {key_content}"

    def _synthesize_process_guidance(self, content: str, job_requirements: Dict,
                                    persona: UniversalPersona, explanation: str,
                                    characteristics: Dict) -> str:
        """Process guidance synthesis for procedural approaches"""
        primary_process = self._safe_get_first_item(job_requirements, 'target_objects', ['processes', 'procedures'])
        opening = f"For systematic implementation of {primary_process}"
        key_content = self._extract_relevant_sentences(content, job_requirements, max_length=400)
        return f"{opening}: {key_content}"

    def _synthesize_decision_support(self, content: str, job_requirements: Dict,
                                    persona: UniversalPersona, explanation: str,
                                    characteristics: Dict) -> str:
        """Decision support synthesis for analytical decision-making"""
        decision_context = self._safe_get_first_item(job_requirements, 'key_themes', ['decisions', 'choices'])
        opening = f"For informed decision-making regarding {decision_context}"
        key_content = self._extract_relevant_sentences(content, job_requirements, max_length=420)
        return f"{opening}: {key_content}"

    def _synthesize_strategic_planning(self, content: str, job_requirements: Dict,
                                      persona: UniversalPersona, explanation: str,
                                      characteristics: Dict) -> str:
        """Strategic planning synthesis for high-level planning"""
        strategic_focus = self._safe_get_first_item(job_requirements, 'key_themes', ['strategy', 'planning'])
        opening = f"For strategic planning of {strategic_focus}"
        key_content = self._extract_relevant_sentences(content, job_requirements, max_length=450)
        return f"{opening}: {key_content}"

    def _synthesize_technical_implementation(self, content: str, job_requirements: Dict,
                                            persona: UniversalPersona, explanation: str,
                                            characteristics: Dict) -> str:
        """Technical implementation synthesis for technical contexts"""
        technical_focus = self._safe_get_first_item(job_requirements, 'target_objects', ['systems', 'solutions'])
        opening = f"For technical implementation of {technical_focus}"
        key_content = self._extract_relevant_sentences(content, job_requirements, max_length=400)
        return f"{opening}: {key_content}"

    def _synthesize_analytical_framework(self, content: str, job_requirements: Dict,
                                        persona: UniversalPersona, explanation: str,
                                        characteristics: Dict) -> str:
        """Analytical framework synthesis for structured analysis"""
        analysis_focus = self._safe_get_first_item(job_requirements, 'target_objects', ['analysis', 'evaluation'])
        opening = f"For comprehensive analytical framework addressing {analysis_focus}"
        key_content = self._extract_relevant_sentences(content, job_requirements, max_length=430)
        return f"{opening}: {key_content}"

    
    def analyze_comprehensive_content_relevance(self, title: str, content: str,
                                              job_requirements: Dict, persona: UniversalPersona,
                                              selected_sections: List[Dict] = None) -> Dict:
        """Enhanced comprehensive analysis with improved scoring"""
        
        if selected_sections is None:
            selected_sections = []
        
        try:
            # Enhanced relevance calculation with more generous scoring
            relevance_score = self._calculate_enhanced_relevance(title, content, job_requirements, persona)
            
            # Content type classification with persona weighting
            content_type_analysis = self._classify_content_with_enhanced_persona_weighting(
                title, content, persona
            )
            
            # Enhanced quality assessment with lower thresholds
            quality_analysis = self._assess_enhanced_quality_lenient(title, content, persona)
            
            # Improved uniqueness analysis
            uniqueness_score = self._calculate_improved_uniqueness(content, selected_sections)
            
            # Enhanced synthesis preview
            synthesis_preview = self._generate_enhanced_synthesis_preview(
                content, job_requirements, persona
            )
            
            # Multi-dimensional ranking scores
            ranking_scores = self.multi_ranker._calculate_enhanced_dimension_scores(
                {'title': title, 'content': content}, job_requirements, persona, selected_sections
            )
            
            return {
                'composite_relevance': max(relevance_score, 0.25),  # Ensure minimum relevance
                'content_type_analysis': content_type_analysis,
                'quality_analysis': quality_analysis,
                'uniqueness_score': uniqueness_score,
                'synthesis_preview': synthesis_preview,
                'dimension_scores': ranking_scores,
                'enhanced_features': {
                    'anti_repetition_enabled': True,
                    'universal_framework_enabled': True,
                    'persona_adaptive_weighting': True,
                    'lenient_thresholds_applied': True,
                    'multi_dimensional_scoring': True
                },
                'selection_boost': self._calculate_selection_boost(
                    title, content, persona, len(selected_sections)
                )
            }
            
        except Exception as e:
            logger.warning(f"Enhanced analysis failed: {e}, using enhanced fallback")
            return self._enhanced_fallback_analysis(title, content, job_requirements, persona)
    
    def _calculate_enhanced_relevance(self, title: str, content: str, job_requirements: Dict, 
                                    persona: UniversalPersona) -> float:
        """Enhanced relevance calculation with more generous scoring"""
        
        combined_text = f"{title} {content}".lower()
        score = 0.3  # Higher base score
        
        # Success keywords with enhanced matching
        success_keywords = job_requirements.get('success_keywords', [])
        for keyword in success_keywords:
            if keyword and len(keyword) > 2:
                keyword_lower = keyword.lower()
                
                # Exact match
                if keyword_lower in combined_text:
                    score += 0.12  # Reduced from 0.15 for more content
                
                # Partial matching for compound terms
                if '_' in keyword_lower or ' ' in keyword_lower:
                    parts = keyword_lower.replace('_', ' ').split()
                    matches = sum(1 for part in parts if len(part) > 3 and part in combined_text)
                    if matches > 0:
                        score += 0.08 * (matches / len(parts))
                
                # Stem matching
                if len(keyword_lower) > 6:
                    stem = keyword_lower[:5]
                    if stem in combined_text:
                        score += 0.04
        
        # Action verbs with more generous scoring
        action_verbs = job_requirements.get('action_verbs', [])
        for verb in action_verbs:
            if verb and verb.lower() in combined_text:
                score += 0.10  # Reduced from 0.12
                
                # Context bonus
                if any(ctx in combined_text for ctx in ['how to', 'method', 'approach', 'way to']):
                    score += 0.03
        
        # Target objects with partial matching
        target_objects = job_requirements.get('target_objects', [])
        for obj in target_objects:
            if obj and len(obj) > 2:
                obj_lower = obj.lower()
                if obj_lower in combined_text:
                    score += 0.10
                # Plural/singular variants
                elif obj_lower.endswith('s') and obj_lower[:-1] in combined_text:
                    score += 0.08
                elif not obj_lower.endswith('s') and f"{obj_lower}s" in combined_text:
                    score += 0.08
        
        # Key themes with enhanced matching
        key_themes = job_requirements.get('key_themes', [])
        for theme in key_themes:
            if theme and len(theme) > 2:
                theme_lower = theme.lower()
                if theme_lower in combined_text:
                    score += 0.08
                # Partial theme matching
                if ' ' in theme_lower:
                    theme_words = theme_lower.split()
                    matches = sum(1 for word in theme_words if len(word) > 3 and word in combined_text)
                    if matches > 0:
                        score += 0.05 * (matches / len(theme_words))
        
        # Enhanced persona-specific bonus
        persona_bonus = self._calculate_enhanced_persona_bonus(combined_text, persona)
        score += persona_bonus
        
        # Document diversity bonus
        if len(combined_text) > 200:  # Longer content gets small bonus
            score += 0.02
        
        # Academic/technical content bonus
        if any(term in combined_text for term in ['research', 'analysis', 'study', 'methodology']):
            score += 0.03
        
        return min(score, 1.0)
    
    def _calculate_enhanced_persona_bonus(self, text: str, persona: UniversalPersona) -> float:
        """Enhanced persona-specific bonus with more comprehensive keywords"""
        
        enhanced_persona_keywords = {
            UniversalPersona.INVESTMENT_ANALYST: [
                'financial', 'investment', 'market', 'analysis', 'valuation', 'portfolio', 
                'equity', 'revenue', 'earnings', 'growth', 'risk', 'return', 'performance',
                'stocks', 'bonds', 'securities', 'asset', 'capital', 'dividend', 'yield'
            ],
            UniversalPersona.UNDERGRADUATE_CHEMISTRY_STUDENT: [
                'chemical', 'chemistry', 'molecular', 'compound', 'reaction', 'element',
                'organic', 'inorganic', 'structure', 'formula', 'laboratory', 'experiment',
                'synthesis', 'analysis', 'spectroscopy', 'chromatography', 'titration', 'ph'
            ],
            UniversalPersona.RESEARCHER: [
                'research', 'study', 'analysis', 'methodology', 'literature', 'findings',
                'investigation', 'evidence', 'data', 'results', 'conclusion', 'hypothesis',
                'experiment', 'survey', 'sample', 'statistical', 'publication', 'peer-reviewed'
            ],
            UniversalPersona.GRADUATE_RESEARCH_STUDENT: [
                'research', 'thesis', 'dissertation', 'methodology', 'literature', 'analysis',
                'academic', 'scholarly', 'investigation', 'study', 'findings', 'publication',
                'advisor', 'committee', 'defense', 'proposal', 'manuscript', 'conference'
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
            UniversalPersona.BUSINESS_ANALYST: [
                'business', 'analysis', 'data', 'metrics', 'performance', 'insights', 'reporting',
                'dashboard', 'kpi', 'roi', 'process', 'optimization', 'efficiency', 'strategy'
            ],
            UniversalPersona.QUANTITATIVE_ANALYST: [
                'quantitative', 'mathematical', 'statistical', 'modeling', 'algorithm', 'data',
                'risk', 'portfolio', 'derivatives', 'volatility', 'correlation', 'regression'
            ]
        }
        
        keywords = enhanced_persona_keywords.get(persona, [])
        if not keywords:
            return 0.0
        
        matches = sum(1 for keyword in keywords if keyword in text)
        
        # Enhanced scoring with diminishing returns
        if matches == 0:
            return 0.0
        elif matches <= 3:
            return matches * 0.04  # 0.04 per match for first 3
        elif matches <= 6:
            return 0.12 + (matches - 3) * 0.03  # 0.03 per match for next 3
        else:
            return 0.21 + (matches - 6) * 0.02  # 0.02 per match for additional
    
    def _classify_content_with_enhanced_persona_weighting(self, title: str, content: str, 
                                                        persona: UniversalPersona) -> Dict:
        """Enhanced content classification with improved persona weighting"""
        
        combined_text = f"{title} {content}".lower()
        content_type_scores = {}
        
        best_content_type = 'general'
        best_score = 0
        
        for content_type, type_data in self.universal_content_types.items():
            patterns = type_data['patterns']
            persona_weights = type_data.get('persona_weights', {})
            
            # Enhanced pattern matching with partial matching
            exact_matches = sum(1 for pattern in patterns if pattern in combined_text)
            partial_matches = 0
            
            # Check for partial matches in compound patterns
            for pattern in patterns:
                if len(pattern) > 6:
                    pattern_parts = pattern.split('_') if '_' in pattern else [pattern]
                    for part in pattern_parts:
                        if len(part) > 4 and part in combined_text:
                            partial_matches += 0.5
            
            base_score = (exact_matches + partial_matches) / len(patterns) if patterns else 0
            
            # Enhanced persona weighting
            persona_weight = persona_weights.get(persona, 0.3)  # Higher default weight
            
            # Boost weight if this is a strong match for persona
            if persona in persona_weights and persona_weights[persona] >= 0.8:
                persona_weight = min(persona_weight * 1.2, 1.0)
            
            weighted_score = base_score * persona_weight
            
            content_type_scores[content_type] = {
                'base_score': base_score,
                'persona_weight': persona_weight,
                'weighted_score': weighted_score,
                'exact_matches': exact_matches,
                'partial_matches': partial_matches
            }
            
            if weighted_score > best_score:
                best_score = weighted_score
                best_content_type = content_type
        
        return {
            'primary_content_type': best_content_type,
            'confidence': min(best_score, 1.0),
            'all_scores': content_type_scores,
            'persona_aligned': best_score > 0.4,  # Reduced threshold
            'content_diversity': len([ct for ct, data in content_type_scores.items() 
                                    if data['weighted_score'] > 0.2])
        }
    
    def _assess_enhanced_quality_lenient(self, title: str, content: str, persona: UniversalPersona) -> Dict:
        """Enhanced quality assessment with more lenient criteria"""
        
        assessment = {
            'overall_quality': 0.0,
            'length_quality': 0.0,
            'information_density': 0.0,
            'structural_quality': 0.0,
            'persona_alignment': 0.0,
            'content_richness': 0.0,
            'passes_quality_gates': False
        }
        
        # More lenient length quality
        content_length = len(content)
        if 100 <= content_length <= 2000:
            assessment['length_quality'] = 1.0
        elif 60 <= content_length <= 3000:
            assessment['length_quality'] = 0.8
        elif 40 <= content_length <= 5000:
            assessment['length_quality'] = 0.6
        else:
            assessment['length_quality'] = max(0.3, min(content_length / 2000, 2000 / content_length))
        
        # Enhanced information density
        words = content.split()
        if words:
            unique_words = len(set(word.lower() for word in words if len(word) > 3))
            total_words = len([word for word in words if len(word) > 3])
            
            if total_words > 0:
                density = unique_words / total_words
                assessment['information_density'] = min(density * 1.3, 1.0)  # More generous
            else:
                assessment['information_density'] = 0.3
        
        # More lenient structural quality
        sentences = [s.strip() for s in re.split(r'[.!?]+', content) if s.strip()]
        if len(sentences) >= 2:  # Reduced from 3
            assessment['structural_quality'] = 0.9
        elif len(sentences) >= 1:
            assessment['structural_quality'] = 0.7
        else:
            assessment['structural_quality'] = 0.4
        
        # Enhanced persona alignment
        persona_bonus = self._calculate_enhanced_persona_bonus(content.lower(), persona)
        assessment['persona_alignment'] = min(persona_bonus * 4, 1.0)  # More generous multiplier
        
        # Content richness assessment
        richness_factors = []
        
        # Numbers and data
        if re.search(r'\d+', content):
            richness_factors.append(0.2)
        
        # Proper nouns and specific terms
        if re.search(r'\b[A-Z][a-z]+\b', content):
            richness_factors.append(0.15)
        
        # Technical terms (long words)
        technical_terms = len([w for w in words if len(w) > 8])
        if technical_terms > 0:
            richness_factors.append(min(0.2, technical_terms * 0.05))
        
        # Domain-specific indicators
        domain_indicators = ['analysis', 'method', 'approach', 'system', 'process', 'research']
        domain_matches = sum(1 for indicator in domain_indicators if indicator in content.lower())
        if domain_matches > 0:
            richness_factors.append(min(0.15, domain_matches * 0.03))
        
        assessment['content_richness'] = sum(richness_factors)
        
        # Overall quality with more balanced weighting
        assessment['overall_quality'] = (
            assessment['length_quality'] * 0.2 +
            assessment['information_density'] * 0.2 +
            assessment['structural_quality'] * 0.2 +
            assessment['persona_alignment'] * 0.2 +
            assessment['content_richness'] * 0.2
        )
        
        # More lenient quality gates
        assessment['passes_quality_gates'] = (
            assessment['overall_quality'] >= 0.4 and  # Reduced from 0.6
            assessment['length_quality'] >= 0.3 and   # Reduced from 0.5
            content_length >= 40                       # Reduced from 100
        )
        
        return assessment
    
    def _calculate_improved_uniqueness(self, content: str, selected_sections: List[Dict]) -> float:
        """Improved uniqueness calculation with more generous scoring"""
        
        if not selected_sections:
            return 0.85  # High uniqueness for first selections
        
        current_words = set(re.findall(r'\b[a-zA-Z]{3,}\b', content.lower()))
        current_bigrams = self._extract_bigrams(content)
        
        max_word_similarity = 0.0
        max_bigram_similarity = 0.0
        
        for selected in selected_sections:
            selected_content = selected.get('content', '')
            selected_words = set(re.findall(r'\b[a-zA-Z]{3,}\b', selected_content.lower()))
            selected_bigrams = self._extract_bigrams(selected_content)
            
            # Word-level similarity
            if current_words and selected_words:
                intersection = current_words.intersection(selected_words)
                union = current_words.union(selected_words)
                word_similarity = len(intersection) / len(union)
                max_word_similarity = max(max_word_similarity, word_similarity)
            
            # Bigram-level similarity
            if current_bigrams and selected_bigrams:
                intersection = current_bigrams.intersection(selected_bigrams)
                union = current_bigrams.union(selected_bigrams)
                bigram_similarity = len(intersection) / len(union)
                max_bigram_similarity = max(max_bigram_similarity, bigram_similarity)
        
        # Enhanced uniqueness factors
        technical_terms = len(re.findall(r'\b[A-Z][a-z]+\b', content))
        specific_numbers = len(re.findall(r'\b\d+(?:\.\d+)?[%$€£¥]?\b', content))
        domain_terms = len([w for w in current_words if len(w) > 8])
        compound_terms = len(re.findall(r'\b[a-zA-Z]+[-_][a-zA-Z]+\b', content))
        
        uniqueness_bonus = min(0.35, (technical_terms + specific_numbers + domain_terms + compound_terms) * 0.015)
        
        # More generous uniqueness calculation
        word_uniqueness = 1.0 - min(max_word_similarity, 0.75)  # Cap penalty at 0.75
        bigram_uniqueness = 1.0 - min(max_bigram_similarity, 0.65)  # Cap penalty at 0.65
        
        # Weighted combination
        overall_uniqueness = (word_uniqueness * 0.4 + bigram_uniqueness * 0.3 + uniqueness_bonus * 0.3)
        
        # Ensure minimum uniqueness for reasonable content
        if len(content) > 100 and overall_uniqueness < 0.3:
            overall_uniqueness = 0.3
        
        return min(overall_uniqueness, 1.0)
    
    def _extract_bigrams(self, content: str) -> Set[str]:
        """Extract meaningful bigrams from content"""
        
        words = re.findall(r'\b[a-zA-Z]{3,}\b', content.lower())
        bigrams = set()
        
        for i in range(len(words) - 1):
            bigram = f"{words[i]} {words[i+1]}"
            if len(bigram) > 8:  # Only meaningful bigrams
                bigrams.add(bigram)
        
        return bigrams
    
    def _generate_enhanced_synthesis_preview(self, content: str, job_requirements: Dict, 
                                           persona: UniversalPersona) -> str:
        """Generate enhanced synthesis preview"""
        
        try:
            # Use the content synthesizer for preview
            preview = self.content_synthesizer._synthesize_persona_optimized(
                content, job_requirements, persona, {'position': 0}, ""
            )
            
            # Truncate for preview
            if len(preview) > 250:
                sentences = re.split(r'[.!?]+', preview)
                if len(sentences) > 1:
                    preview = sentences[0] + '.'
                else:
                    preview = preview[:250] + "..."
            
            return preview
            
        except Exception as e:
            logger.warning(f"Enhanced synthesis preview generation failed: {e}")
            return self._simple_synthesis_preview(content, job_requirements, persona)
    
    def _simple_synthesis_preview(self, content: str, job_requirements: Dict, 
                                persona: UniversalPersona) -> str:
        """Simple synthesis preview fallback"""
        
        # Extract key elements
        success_keywords = job_requirements.get('success_keywords', [])
        action_verbs = job_requirements.get('action_verbs', [])
        
        # Generate simple opening
        if success_keywords:
            opening = f"To effectively address {success_keywords[0]}"
        elif action_verbs:
            opening = f"To systematically {action_verbs[0]}"
        else:
            opening = "For comprehensive implementation"
        
        # Extract first meaningful sentence
        sentences = [s.strip() for s in re.split(r'[.!?]+', content) if s.strip() and len(s) > 20]
        if sentences:
            content_preview = sentences[0][:150]
        else:
            content_preview = content[:150] if content else "relevant content"
        
        return f"{opening}: {content_preview}..."
    
    def _calculate_selection_boost(self, title: str, content: str, persona: UniversalPersona, 
                                 selected_count: int) -> float:
        """Calculate selection boost to improve content selection"""
        
        boost = 0.0
        combined_text = f"{title} {content}".lower()
        
        # Length boost for substantial content
        content_length = len(content)
        if content_length > 300:
            boost += 0.05
        elif content_length > 150:
            boost += 0.03
        
        # Diversity boost (prefer different document sources)
        if selected_count < 3:  # First few selections get boost
            boost += 0.02
        
        # Content type boost for persona
        persona_content_preferences = {
            UniversalPersona.RESEARCHER: ['research', 'study', 'analysis', 'methodology'],
            UniversalPersona.INVESTMENT_ANALYST: ['financial', 'investment', 'market', 'analysis'],
            UniversalPersona.UNDERGRADUATE_CHEMISTRY_STUDENT: ['chemical', 'chemistry', 'molecular', 'compound'],
            UniversalPersona.CLINICAL_RESEARCHER: ['clinical', 'medical', 'patient', 'treatment']
        }
        
        preferred_terms = persona_content_preferences.get(persona, [])
        term_matches = sum(1 for term in preferred_terms if term in combined_text)
        if term_matches > 0:
            boost += min(0.08, term_matches * 0.02)
        
        # Quality content indicators boost
        quality_indicators = ['methodology', 'analysis', 'research', 'study', 'investigation', 'evaluation']
        quality_matches = sum(1 for indicator in quality_indicators if indicator in combined_text)
        if quality_matches > 0:
            boost += min(0.06, quality_matches * 0.015)
        
        return boost
    
    def _enhanced_fallback_analysis(self, title: str, content: str, job_requirements: Dict, 
                                  persona: UniversalPersona) -> Dict:
        """Enhanced fallback analysis when main analysis fails"""
        
        combined_text = f"{title} {content}".lower()
        
        # Simple but effective relevance calculation
        relevance = 0.4  # Higher base relevance
        
        # Basic keyword matching
        success_keywords = job_requirements.get('success_keywords', [])
        for keyword in success_keywords:
            if keyword and keyword.lower() in combined_text:
                relevance += 0.08
        
        # Ensure reasonable minimum
        relevance = max(relevance, 0.35)
        relevance = min(relevance, 1.0)
        
        return {
            'composite_relevance': relevance,
            'content_type_analysis': {
                'primary_content_type': 'general', 
                'confidence': 0.6,
                'persona_aligned': True
            },
            'quality_analysis': {
                'overall_quality': 0.6, 
                'passes_quality_gates': True,
                'length_quality': 0.7,
                'information_density': 0.5,
                'structural_quality': 0.6
            },
            'uniqueness_score': 0.75,
            'synthesis_preview': content[:200] + "..." if len(content) > 200 else content,
            'dimension_scores': {
                'keyword_relevance': relevance * 0.8,
                'content_uniqueness': 0.75,
                'actionability_score': 0.5,
                'persona_context_fit': 0.6
            },
            'enhanced_features': {
                'anti_repetition_enabled': False,
                'universal_framework_enabled': True,
                'persona_adaptive_weighting': True,
                'lenient_thresholds_applied': True,
                'fallback_mode': True
            },
            'selection_boost': 0.05
        }
    
    # Legacy compatibility methods
    def analyze_universal_content_relevance(self, text: str, job_requirements) -> Dict:
        """Legacy method for backward compatibility with enhanced features"""
        
        # Determine persona from job_requirements or use default
        if hasattr(job_requirements, 'persona'):
            persona = job_requirements.persona
        else:
            persona = UniversalPersona.RESEARCHER
        
        # Convert job_requirements to dict format
        job_req_dict = {}
        for attr in ['success_keywords', 'action_verbs', 'target_objects', 'key_themes']:
            if hasattr(job_requirements, attr):
                job_req_dict[attr] = getattr(job_requirements, attr, [])
        
        # Use comprehensive analysis
        full_analysis = self.analyze_comprehensive_content_relevance(
            "", text, job_req_dict, persona
        )
        
        # Return legacy format with enhanced scores
        return {
            'relevance_score': full_analysis['composite_relevance'],
            'content_type_score': full_analysis['content_type_analysis']['confidence'],
            'quality_score': full_analysis['quality_analysis']['overall_quality'],
            'concept_density': full_analysis.get('dimension_scores', {}).get('quality_indicators', 0.5),
            'actionability_score': full_analysis.get('dimension_scores', {}).get('actionability_score', 0.5),
            'persona_alignment': full_analysis.get('dimension_scores', {}).get('persona_context_fit', 0.5),
            'enhanced_features_active': True
        }

