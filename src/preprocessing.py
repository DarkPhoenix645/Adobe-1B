import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import pdfplumber
import PyPDF2
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import mimetypes
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import DBSCAN

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EnhancedDocumentPreprocessor:
    def __init__(self, max_file_size_mb: int = 50, timeout_per_doc: int = 120):
        self.max_file_size_mb = max_file_size_mb
        self.timeout_per_doc = timeout_per_doc
        self.supported_extensions = {'.pdf'}
        
        # Enhanced section detection patterns with confidence scores
        self.section_patterns = [
            (r'^\d+\.\s+[A-Z][^.]{5,}$', 0.9, 1),  # Numbered sections (high confidence)
            (r'^[A-Z][A-Z\s]{5,50}$', 0.8, 1),     # ALL CAPS headers
            (r'^(Abstract|Introduction|Methodology|Method|Results|Discussion|Conclusion|References|Bibliography|Appendix)', 0.95, 1),
            (r'^\d+\.\d+\s+[A-Z][^.]{5,}$', 0.85, 2),  # Subsections
            (r'^Chapter\s+\d+', 0.9, 1),             # Chapters
            (r'^Section\s+\d+', 0.9, 1),            # Explicit sections
            (r'^[IVX]+\.\s+[A-Z]', 0.8, 1),         # Roman numerals
            (r'^#{1,3}\s+[A-Z]', 0.7, 1),           # Markdown headers
        ]
        
        # Document type detection for enhanced processing
        self.doc_type_indicators = {
            'academic': ['abstract', 'methodology', 'references', 'citation', 'hypothesis'],
            'business': ['revenue', 'profit', 'market', 'financial', 'strategy', 'performance'],
            'technical': ['algorithm', 'implementation', 'system', 'architecture', 'specification'],
            'educational': ['learning', 'student', 'course', 'curriculum', 'assignment']
        }

    def extract_sections(self, document_paths: List[str]) -> List[Dict]:
        """Enhanced extraction with document type detection and quality scoring"""
        if not document_paths:
            logger.warning("No document paths provided")
            return []
        
        # Validate all files first
        valid_files = []
        for path in document_paths:
            is_valid, message = self._validate_file(path)
            if is_valid:
                valid_files.append(path)
            else:
                logger.error(f"Invalid file {path}: {message}")
        
        if not valid_files:
            logger.error("No valid files to process")
            return []
        
        all_sections = []
        
        # Process files with enhanced extraction
        with ThreadPoolExecutor(max_workers=min(4, len(valid_files))) as executor:
            future_to_file = {
                executor.submit(self._enhanced_extract_single_pdf, file_path): file_path 
                for file_path in valid_files
            }
            
            for future in future_to_file:
                file_path = future_to_file[future]
                try:
                    sections = future.result(timeout=self.timeout_per_doc)
                    all_sections.extend(sections)
                except TimeoutError:
                    logger.error(f"Timeout processing {file_path}")
                except Exception as e:
                    logger.error(f"Error processing {file_path}: {e}")
        
        logger.info(f"Extracted {len(all_sections)} sections from {len(valid_files)} documents")
        
        # Enhanced post-processing with quality scoring
        return self._enhanced_post_process_sections(all_sections)

    def _enhanced_extract_single_pdf(self, file_path: str) -> List[Dict]:
        """Enhanced PDF extraction with document type detection and quality scoring"""
        try:
            path = Path(file_path)
            sections = []
            
            # Detect document type first
            doc_type = self._detect_document_type(path)
            logger.info(f"Detected document type: {doc_type} for {path.name}")
            
            # Primary extraction with enhanced processing
            try:
                sections = self._enhanced_extract_with_pdfplumber(path, doc_type)
                if sections:
                    logger.info(f"Enhanced extraction: {len(sections)} sections from {path.name}")
                    return sections
            except Exception as e:
                logger.warning(f"Enhanced PDFPlumber failed for {path.name}: {e}")
            
            # Fallback to standard extraction
            try:
                sections = self._fallback_extract_with_pypdf2(path)
                if sections:
                    logger.info(f"Fallback extraction: {len(sections)} sections from {path.name}")
                    return sections
            except Exception as e:
                logger.warning(f"PyPDF2 fallback failed for {path.name}: {e}")
            
            # Last resort: create minimal section
            return [{
                'id': f"{path.stem}_section_1",
                'title': f"Document: {path.stem}",
                'content': f"Unable to extract detailed content from {path.name}",
                'page_number': 1,
                'document_source': path.name,
                'level': 1,
                'confidence': 0.3,
                'doc_type': 'unknown'
            }]
            
        except Exception as e:
            logger.error(f"Complete extraction failure for {file_path}: {e}")
            return []

    def _detect_document_type(self, path: Path) -> str:
        """Detect document type for enhanced processing"""
        try:
            # Quick scan of first few pages for type indicators
            with pdfplumber.open(path) as pdf:
                sample_text = ""
                for page in pdf.pages[:3]:  # Sample first 3 pages
                    text = page.extract_text()
                    if text:
                        sample_text += text.lower()
                
                # Score each document type
                type_scores = {}
                for doc_type, indicators in self.doc_type_indicators.items():
                    score = sum(1 for indicator in indicators if indicator in sample_text)
                    type_scores[doc_type] = score / len(indicators)
                
                # Return type with highest score
                if type_scores:
                    best_type = max(type_scores, key=type_scores.get)
                    if type_scores[best_type] > 0.2:  # Minimum threshold
                        return best_type
                
                return 'general'
                
        except Exception as e:
            logger.warning(f"Document type detection failed: {e}")
            return 'general'

    def _enhanced_extract_with_pdfplumber(self, path: Path, doc_type: str) -> List[Dict]:
        """Enhanced extraction with type-specific optimizations"""
        sections = []
        current_section = None
        section_id = 0
        
        with pdfplumber.open(path) as pdf:
            for page_num, page in enumerate(pdf.pages[:50], 1):  # Process up to 50 pages
                try:
                    text = page.extract_text()
                    if not text or len(text.strip()) < 10:
                        continue
                    
                    # Enhanced text preprocessing
                    cleaned_text = self._enhanced_text_cleaning(text)
                    lines = cleaned_text.split('\n')
                    
                    for line in lines:
                        line = line.strip()
                        if len(line) < 3:
                            continue
                        
                        # Enhanced header detection with confidence scoring
                        header_result = self._enhanced_header_detection(line, doc_type)
                        
                        if header_result['is_header']:
                            # Save previous section with quality assessment
                            if current_section and len(current_section['content'].strip()) > 20:
                                current_section = self._assess_section_quality(current_section, doc_type)
                                sections.append(current_section)
                            
                            # Start new section with enhanced metadata
                            section_id += 1
                            current_section = {
                                'id': f"{path.stem}_section_{section_id}",
                                'title': line[:200],
                                'content': '',
                                'page_number': page_num,
                                'document_source': path.name,
                                'level': header_result['level'],
                                'confidence': header_result['confidence'],
                                'doc_type': doc_type,
                                'header_pattern': header_result['pattern']
                            }
                        elif current_section:
                            # Enhanced content addition with length management
                            if len(current_section['content']) < 8000:  # Increased limit
                                current_section['content'] += ' ' + line
                
                except Exception as e:
                    logger.warning(f"Error processing page {page_num} of {path.name}: {e}")
                    continue
            
            # Process final section
            if current_section and len(current_section['content'].strip()) > 20:
                current_section = self._assess_section_quality(current_section, doc_type)
                sections.append(current_section)
        
        return sections

    def _enhanced_text_cleaning(self, text: str) -> str:
        """Enhanced text cleaning for better structure preservation"""
        # Normalize whitespace while preserving line breaks
        text = re.sub(r' +', ' ', text)  # Multiple spaces to single
        text = re.sub(r'\n +', '\n', text)  # Remove leading spaces on lines
        
        # Fix common PDF extraction issues
        text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)  # Add space between camelCase
        text = re.sub(r'([.!?])([A-Z])', r'\1 \2', text)  # Add space after sentence
        
        # Remove page headers/footers patterns
        lines = text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            line = line.strip()
            # Skip likely headers/footers (short lines with numbers, common phrases)
            if len(line) < 5 or re.match(r'^\d+$', line) or line.lower() in ['page', 'chapter']:
                continue
            cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines)

    def _enhanced_header_detection(self, line: str, doc_type: str) -> Dict:
        """Enhanced header detection with confidence scoring and type-specific rules"""
        if len(line) > 300:  # Too long to be a header
            return {'is_header': False, 'confidence': 0.0, 'level': 0, 'pattern': None}
        
        best_match = {'is_header': False, 'confidence': 0.0, 'level': 3, 'pattern': None}
        
        # Test against all patterns
        for pattern, confidence, level in self.section_patterns:
            if re.match(pattern, line, re.IGNORECASE):
                if confidence > best_match['confidence']:
                    best_match = {
                        'is_header': True,
                        'confidence': confidence,
                        'level': level,
                        'pattern': pattern
                    }
        
        # Document type specific adjustments
        if best_match['is_header']:
            if doc_type == 'academic':
                # Boost confidence for academic patterns
                academic_terms = ['abstract', 'introduction', 'methodology', 'results', 'conclusion']
                if any(term in line.lower() for term in academic_terms):
                    best_match['confidence'] = min(1.0, best_match['confidence'] + 0.1)
            
            elif doc_type == 'business':
                # Boost confidence for business patterns
                business_terms = ['executive summary', 'financial', 'market', 'strategy']
                if any(term in line.lower() for term in business_terms):
                    best_match['confidence'] = min(1.0, best_match['confidence'] + 0.1)
        
        return best_match

    def _assess_section_quality(self, section: Dict, doc_type: str) -> Dict:
        """Assess section quality for better relevance scoring"""
        content = section['content'].strip()
        quality_score = 0.5  # Base quality
        
        # Content length assessment
        if 100 <= len(content) <= 5000:
            quality_score += 0.2
        elif len(content) > 5000:
            quality_score += 0.1
        
        # Content richness assessment
        sentences = re.split(r'[.!?]+', content)
        if len(sentences) >= 3:
            quality_score += 0.1
        
        # Technical term density (indicates substantial content)
        words = content.split()
        if len(words) > 0:
            technical_words = len([w for w in words if len(w) > 6])
            tech_ratio = technical_words / len(words)
            if tech_ratio > 0.3:
                quality_score += 0.1
        
        # Document type specific quality indicators
        if doc_type == 'academic':
            if any(term in content.lower() for term in ['analysis', 'study', 'research', 'findings']):
                quality_score += 0.1
        elif doc_type == 'business':
            if any(term in content.lower() for term in ['revenue', 'profit', 'market', 'strategy']):
                quality_score += 0.1
        
        section['quality_score'] = min(1.0, quality_score)
        return section

    def _enhanced_post_process_sections(self, sections: List[Dict]) -> List[Dict]:
        """Enhanced post-processing with semantic clustering and deduplication"""
        if not sections:
            return sections
        
        # Filter out very poor quality sections
        quality_threshold = 0.4
        filtered_sections = [s for s in sections if s.get('quality_score', 0.5) >= quality_threshold]
        
        logger.info(f"Quality filtering: {len(sections)} -> {len(filtered_sections)} sections")
        
        # Enhanced deduplication using semantic similarity
        deduplicated_sections = self._semantic_deduplication(filtered_sections)
        
        # Final cleaning and standardization
        final_sections = []
        for section in deduplicated_sections:
            # Enhanced content cleaning
            content = section['content']
            content = re.sub(r'\s+', ' ', content)  # Normalize whitespace
            content = re.sub(r'[^\w\s.,!?();:\-\'\"]+', '', content)  # Clean special chars
            section['content'] = content[:5000]  # Limit but increased length
            
            # Ensure required fields with defaults
            section.setdefault('id', f"section_{len(final_sections)}")
            section.setdefault('title', 'Untitled Section')
            section.setdefault('page_number', 1)
            section.setdefault('level', 1)
            section.setdefault('confidence', 0.5)
            section.setdefault('quality_score', 0.5)
            section.setdefault('doc_type', 'general')
            
            final_sections.append(section)
        
        logger.info(f"Final processing: {len(deduplicated_sections)} -> {len(final_sections)} sections")
        return final_sections

    def _semantic_deduplication(self, sections: List[Dict]) -> List[Dict]:
        """Remove semantically similar sections using TF-IDF clustering"""
        if len(sections) <= 1:
            return sections
        
        try:
            # Extract content for similarity analysis
            contents = [section.get('content', '') for section in sections]
            
            # Use TF-IDF for semantic similarity
            vectorizer = TfidfVectorizer(
                max_features=1000,
                stop_words='english',
                min_df=1,
                max_df=0.8,
                ngram_range=(1, 2)
            )
            
            tfidf_matrix = vectorizer.fit_transform(contents)
            
            # Use DBSCAN for clustering similar sections
            clustering = DBSCAN(eps=0.3, min_samples=1, metric='cosine')
            cluster_labels = clustering.fit_predict(tfidf_matrix.toarray())
            
            # Keep best section from each cluster
            unique_sections = []
            processed_clusters = set()
            
            for i, label in enumerate(cluster_labels):
                if label in processed_clusters:
                    continue
                
                # Find all sections in this cluster
                cluster_sections = [sections[j] for j, l in enumerate(cluster_labels) if l == label]
                
                # Keep the highest quality section from the cluster
                best_section = max(cluster_sections, key=lambda x: x.get('quality_score', 0.5))
                unique_sections.append(best_section)
                processed_clusters.add(label)
            
            logger.info(f"Semantic deduplication: {len(sections)} -> {len(unique_sections)} sections")
            return unique_sections
            
        except Exception as e:
            logger.warning(f"Semantic deduplication failed: {e}")
            return sections

    def _validate_file(self, file_path: str) -> Tuple[bool, str]:
        """Enhanced file validation with better error messages"""
        try:
            path = Path(file_path)
            
            if not path.exists():
                return False, f"File does not exist: {file_path}"
            
            if path.suffix.lower() not in self.supported_extensions:
                return False, f"Unsupported file type: {path.suffix}"
            
            size_mb = path.stat().st_size / (1024 * 1024)
            if size_mb > self.max_file_size_mb:
                return False, f"File too large: {size_mb:.1f}MB > {self.max_file_size_mb}MB"
            
            # Enhanced PDF validation
            try:
                with open(path, 'rb') as f:
                    pdf_header = f.read(8)
                    if not pdf_header.startswith(b'%PDF-'):
                        return False, "File is not a valid PDF"
                    
                    # Try to open with pdfplumber for validation
                    with pdfplumber.open(path) as pdf:
                        if len(pdf.pages) == 0:
                            return False, "PDF has no readable pages"
            except Exception:
                return False, "Cannot read file as valid PDF"
            
            return True, "Valid"
            
        except Exception as e:
            return False, f"Validation error: {e}"

    def _fallback_extract_with_pypdf2(self, path: Path) -> List[Dict]:
        """Enhanced fallback extraction using PyPDF2"""
        sections = []
        
        try:
            with open(path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                
                for page_num, page in enumerate(pdf_reader.pages[:50], 1):
                    try:
                        text = page.extract_text()
                        if text and len(text.strip()) > 50:  # Increased minimum content
                            # Create more meaningful sections from PyPDF2 extraction
                            cleaned_text = self._enhanced_text_cleaning(text)
                            
                            sections.append({
                                'id': f"{path.stem}_page_{page_num}",
                                'title': f"Page {page_num} Content",
                                'content': cleaned_text[:3000],
                                'page_number': page_num,
                                'document_source': path.name,
                                'level': 1,
                                'confidence': 0.6,  # Medium confidence for fallback
                                'quality_score': 0.5,
                                'doc_type': 'general'
                            })
                    except Exception as e:
                        logger.warning(f"Error extracting page {page_num}: {e}")
                        continue
        except Exception as e:
            logger.error(f"PyPDF2 fallback extraction failed: {e}")
        
        return sections
