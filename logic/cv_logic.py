from dotenv import load_dotenv
import os
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass, field
from pathlib import Path
import re
import json
import logging
import numpy as np
from datetime import datetime
import concurrent.futures

try:
    from groq import Groq
    from sklearn.metrics.pairwise import cosine_similarity
    from sentence_transformers import SentenceTransformer
    import chromadb
    from spellchecker import SpellChecker
    from textstat import flesch_reading_ease
except ImportError as e:
    raise ImportError(f"Missing required library: {e}. Please install with: pip install groq scikit-learn sentence-transformers chromadb pyspellchecker textstat python-dotenv")

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env file. Please add it to your .env file.")

# Configure logger
logger = logging.getLogger(__name__)

@dataclass
class SkillRequirement:
    name: str
    years_required: int
    importance: float = 1.0

    def __post_init__(self):
        self.name = self.name.lower().strip()

@dataclass
class SkillMatrix:
    must_have: List[SkillRequirement] = field(default_factory=list)
    nice_to_have: List[SkillRequirement] = field(default_factory=list)

    @property
    def all_skills(self) -> List[SkillRequirement]:
        return self.must_have + self.nice_to_have

    def __post_init__(self):
        for skill_list in [self.must_have, self.nice_to_have]:
            for skill in skill_list:
                skill.name = skill.name.lower().strip()

@dataclass
class CVScore:
    filename: str
    standardized_score: float
    must_have_score: float
    nice_to_have_score: float
    seniority_level: str
    semantic_score: float
    standards_score: float
    missing_skills: List[str]
    found_skills: List[str] = field(default_factory=list)
    raw_score: float = 0.0
    analysis_timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

@dataclass
class MatcherConfig:
    weights: Dict[str, float] = field(default_factory=lambda: {'must_have': 0.45, 'nice_to_have': 0.15, 'embedding': 0.20, 'standards': 0.20})
    seniority_thresholds: Dict[str, int] = field(default_factory=lambda: {'Senior': 5, 'Mid-level': 2, 'Junior': 0})
    general_experience_patterns: List[str] = field(default_factory=lambda: [r'(\d+)\+?\s*years? of (?:professional\s+)?experience', r'over\s*(\d+)\s*years? of experience', r'(\d+)\s*years? in the industry', r'experience(?: of)?\s*(\d+)\s*years?'])
    standard_cv_sections: List[str] = field(default_factory=lambda: ['summary', 'experience', 'education', 'skills', 'profile', 'objective', 'work experience', 'employment', 'career', 'qualifications'])
    skill_patterns: List[str] = field(default_factory=lambda: [r'\b{skill}\b'])
    experience_patterns: List[str] = field(default_factory=lambda: [r'(\d+)\+?\s*(?:years?|yrs?)\s*(?:of\s+)?(?:experience\s+)?(?:in\s+|with\s+|using\s+)?{skill}', r'{skill}[\s\w,]*\(?(\d+)\+?\s*(?:years?|yrs?)\)?', r'(\d+)\+?\s*(?:years?|yrs?)[\s\w,]*{skill}'])

    def __post_init__(self):
        self.validate_weights()

    def validate_weights(self):
        if not np.isclose(sum(self.weights.values()), 1.0):
            logger.warning(f"Scoring weights do not sum to 1.0 (sum={sum(self.weights.values())}). Normalization is recommended.")

class HolisticCVMatcher:
    ENHANCED_SYSTEM_PROMPT = """You are an expert recruitment analyst. Analyze the job description to extract technical skills and requirements. Instructions: 1. Extract technical skills, tools, frameworks, languages, and methodologies. 2. For each skill, determine required years of experience (default to 0 if not specified). 3. Categorize skills into 'must_have' (essential/required) and 'nice_to_have' (preferred/bonus). Return ONLY a valid JSON object with this structure: {"must_have": [{"skill": "Python", "years": 5, "importance": 1.0}], "nice_to_have": [{"skill": "Docker", "years": 1, "importance": 0.7}]} Importance ranges from 0.1 to 1.0."""

    def __init__(self, config: Optional[MatcherConfig] = None, db_path: str = "./cv_database"):
        self.config = config or MatcherConfig()
        try:
            self.client = Groq(api_key=api_key)
            self.model = SentenceTransformer('all-MiniLM-L6-v2')
            self.spell_checker = SpellChecker()
            self.chroma_client = chromadb.PersistentClient(path=db_path)
            self.cv_collection = self.chroma_client.get_or_create_collection(name="cv_embeddings", metadata={"hnsw:space": "cosine"})
            logger.info(f"Matcher initialized successfully. Database: {db_path}")
        except Exception as e:
            logger.error(f"Failed to initialize matcher: {e}")
            raise

    def build_skill_matrix_from_jd(self, jd_text: str) -> SkillMatrix:
        logger.info("Extracting skills from job description using LLM...")
        try:
            chat_completion = self.client.chat.completions.create(
                messages=[{"role": "system", "content": self.ENHANCED_SYSTEM_PROMPT}, {"role": "user", "content": jd_text}],
                model="llama3-70b-8192", temperature=0.1, response_format={"type": "json_object"}
            )
            response_content = chat_completion.choices[0].message.content
            if '```json' in response_content:
                response_content = response_content.split('```json\n')[1].split('```')[0]
            data = json.loads(response_content)
            must_have = [SkillRequirement(name=s['skill'], years_required=s.get('years', 0), importance=s.get('importance', 1.0)) for s in data.get('must_have', []) if 'skill' in s]
            nice_to_have = [SkillRequirement(name=s['skill'], years_required=s.get('years', 0), importance=s.get('importance', 0.7)) for s in data.get('nice_to_have', []) if 'skill' in s]
            return SkillMatrix(must_have=must_have, nice_to_have=nice_to_have)
        except Exception as e:
            logger.error(f"An error occurred while building skill matrix: {e}", exc_info=True)
            return SkillMatrix()

    def _enhanced_skill_matching(self, skill_name: str, cv_text: str) -> Tuple[bool, int]:
        cv_lower, skill_lower = cv_text.lower(), skill_name.lower()
        found, max_years = False, 0
        for pattern in self.config.skill_patterns:
            if re.search(pattern.format(skill=re.escape(skill_lower)), cv_lower, re.IGNORECASE):
                found = True
                break
        if found:
            for exp_pattern in self.config.experience_patterns:
                matches = re.findall(exp_pattern.format(skill=re.escape(skill_lower)), cv_lower, re.IGNORECASE)
                if matches:
                    years = [int(match) for match in matches if match.isdigit()]
                    if years: max_years = max(max_years, max(years))
        return found, max_years

    def determine_seniority_level(self, cv_text: str, skill_matrix: SkillMatrix) -> str:
        """
        Determine seniority level based on multiple factors:
        1. Total years of experience
        2. Skill-specific experience
        3. Position titles and keywords
        4. Educational background and career progression
        """
        cv_lower = cv_text.lower()
        
        # Extract total years of experience using various patterns
        total_years_experience = 0
        
        # Pattern 1: General experience patterns
        for pattern in self.config.general_experience_patterns:
            matches = re.findall(pattern, cv_lower, re.IGNORECASE)
            if matches:
                years = [int(match) for match in matches if match.isdigit()]
                if years:
                    total_years_experience = max(total_years_experience, max(years))
        
        # Pattern 2: Work history date ranges (estimate from employment dates)
        date_patterns = [
            r'(\d{4})\s*[-–]\s*(\d{4})',  # 2020-2024
            r'(\d{4})\s*[-–]\s*present',  # 2020-present
            r'(\d{4})\s*[-–]\s*current',  # 2020-current
            r'(\d{1,2})/(\d{4})\s*[-–]\s*(\d{1,2})/(\d{4})',  # 01/2020-12/2023
            r'(\d{1,2})/(\d{4})\s*[-–]\s*present',  # 01/2020-present
        ]
        
        employment_years = []
        current_year = datetime.now().year
        
        for pattern in date_patterns:
            matches = re.findall(pattern, cv_lower, re.IGNORECASE)
            for match in matches:
                if len(match) == 2:  # Year format
                    start_year = int(match[0])
                    if 'present' in match[1].lower() or 'current' in match[1].lower():
                        end_year = current_year
                    else:
                        end_year = int(match[1])
                    employment_years.append(end_year - start_year)
                elif len(match) == 4:  # Month/Year format
                    start_year = int(match[1])
                    end_year = int(match[3])
                    employment_years.append(end_year - start_year)
                elif len(match) == 3:  # Month/Year to present
                    start_year = int(match[1])
                    employment_years.append(current_year - start_year)
        
        if employment_years:
            estimated_total_years = sum(employment_years)
            total_years_experience = max(total_years_experience, estimated_total_years)
        
        # Pattern 3: Skill-specific experience
        skill_years = []
        for skill in skill_matrix.all_skills:
            _, years = self._enhanced_skill_matching(skill.name, cv_text)
            if years > 0:
                skill_years.append(years)
        
        if skill_years:
            avg_skill_years = sum(skill_years) / len(skill_years)
            total_years_experience = max(total_years_experience, avg_skill_years)
        
        # Pattern 4: Position titles and seniority indicators
        senior_keywords = [
            'senior', 'lead', 'principal', 'architect', 'manager', 'director',
            'head of', 'chief', 'vp', 'vice president', 'team lead', 'tech lead',
            'technical lead', 'staff', 'expert', 'specialist', 'consultant'
        ]
        
        mid_keywords = [
            'developer', 'engineer', 'analyst', 'programmer', 'software engineer',
            'full stack', 'backend', 'frontend', 'devops', 'data scientist'
        ]
        
        junior_keywords = [
            'junior', 'entry level', 'graduate', 'intern', 'trainee', 'assistant',
            'associate', 'new grad', 'recent graduate', 'fresher', 'beginner'
        ]
        
        # Count keyword occurrences
        senior_count = sum(1 for keyword in senior_keywords if keyword in cv_lower)
        mid_count = sum(1 for keyword in mid_keywords if keyword in cv_lower)
        junior_count = sum(1 for keyword in junior_keywords if keyword in cv_lower)
        
        # Pattern 5: Educational background
        education_patterns = [
            r'bachelor',
            r'master',
            r'phd',
            r'mba',
            r'degree',
            r'university',
            r'college'
        ]
        
        has_education = any(re.search(pattern, cv_lower) for pattern in education_patterns)
        
        # Pattern 6: Recent graduate indicators
        recent_grad_patterns = [
            r'graduated.*(\d{4})',
            r'degree.*(\d{4})',
            r'class of (\d{4})',
            r'graduation.*(\d{4})'
        ]
        
        graduation_years = []
        for pattern in recent_grad_patterns:
            matches = re.findall(pattern, cv_lower)
            for match in matches:
                if isinstance(match, str) and match.isdigit():
                    graduation_years.append(int(match))
        
        is_recent_graduate = any(current_year - year <= 2 for year in graduation_years)
        
        # Scoring logic
        seniority_score = 0
        
        # Factor 1: Years of experience (40% weight)
        if total_years_experience >= self.config.seniority_thresholds['Senior']:
            seniority_score += 40
        elif total_years_experience >= self.config.seniority_thresholds['Mid-level']:
            seniority_score += 25
        else:
            seniority_score += 10
        
        # Factor 2: Position titles (30% weight)
        if senior_count > 0:
            seniority_score += 30
        elif mid_count > 0 and junior_count == 0:
            seniority_score += 20
        elif junior_count > 0:
            seniority_score += 5
        
        # Factor 3: Skill proficiency (20% weight)
        if len(skill_years) > 0:
            max_skill_years = max(skill_years)
            if max_skill_years >= 5:
                seniority_score += 20
            elif max_skill_years >= 2:
                seniority_score += 15
            else:
                seniority_score += 5
        
        # Factor 4: Education and career progression (10% weight)
        if has_education and not is_recent_graduate:
            seniority_score += 10
        elif is_recent_graduate:
            seniority_score += 3
        
        # Determine final seniority level
        if seniority_score >= 70 or total_years_experience >= 5:
            return "Senior"
        elif seniority_score >= 40 or total_years_experience >= 2:
            return "Mid-level"
        else:
            return "Junior"

    def compute_embedding_similarity(self, cv_text: str, jd_text: str) -> float:
        """Compute semantic similarity between CV and job description"""
        try:
            cv_embedding = self.model.encode([cv_text])
            jd_embedding = self.model.encode([jd_text])
            similarity = cosine_similarity(cv_embedding, jd_embedding)[0][0]
            return max(0.0, min(1.0, similarity))
        except Exception as e:
            logger.error(f"Error computing embedding similarity: {e}")
            return 0.0

    def assess_cv_standards(self, cv_text: str) -> float:
        """Assess CV quality based on structure, length, and readability"""
        try:
            # Check for standard CV sections
            sections_found = sum(1 for section in self.config.standard_cv_sections 
                               if section in cv_text.lower())
            section_score = min(1.0, sections_found / len(self.config.standard_cv_sections))
            
            # Check length (not too short, not too long)
            word_count = len(cv_text.split())
            if 200 <= word_count <= 2000:
                length_score = 1.0
            elif word_count < 200:
                length_score = word_count / 200
            else:
                length_score = max(0.5, 2000 / word_count)
            
            # Check readability
            try:
                readability_score = flesch_reading_ease(cv_text)
                readability_normalized = max(0.0, min(1.0, (readability_score - 30) / 70))
            except:
                readability_normalized = 0.7
            
            # Spelling check (sample first 500 words)
            words_to_check = cv_text.split()[:500]
            misspelled = self.spell_checker.unknown(words_to_check)
            spelling_score = max(0.0, 1.0 - (len(misspelled) / len(words_to_check)))
            
            # Weighted average
            return (section_score * 0.3 + length_score * 0.3 + 
                   readability_normalized * 0.2 + spelling_score * 0.2)
        except Exception as e:
            logger.error(f"Error assessing CV standards: {e}")
            return 0.5

    def score_single_cv(self, cv_text: str, filename: str, jd_text: str, skill_matrix: SkillMatrix) -> CVScore:
        try:
            presence_vec, matched_skills = [], []
            for req in skill_matrix.all_skills:
                found, _ = self._enhanced_skill_matching(req.name, cv_text)
                presence_vec.append(1 if found else 0)
                if found: matched_skills.append(req.name)
            
            num_must, num_nice = len(skill_matrix.must_have), len(skill_matrix.nice_to_have)
            must_score = sum(presence_vec[:num_must]) / num_must if num_must > 0 else 1.0
            nice_score = sum(presence_vec[num_must:]) / num_nice if num_nice > 0 else 1.0
            
            semantic_score = self.compute_embedding_similarity(cv_text, jd_text)
            standards_score = self.assess_cv_standards(cv_text)
            seniority_level = self.determine_seniority_level(cv_text, skill_matrix)
            
            component_scores = {
                'must_have': must_score, 
                'nice_to_have': nice_score, 
                'embedding': semantic_score, 
                'standards': standards_score
            }
            
            final_score = sum(component_scores[comp] * self.config.weights[comp] 
                            for comp in self.config.weights)
            standardized_score = round(100 / (1 + np.exp(-10 * (final_score - 0.55))), 1)

            return CVScore(
                filename=filename, 
                standardized_score=standardized_score, 
                must_have_score=component_scores['must_have'],
                nice_to_have_score=component_scores['nice_to_have'], 
                seniority_level=seniority_level,
                semantic_score=component_scores['embedding'], 
                standards_score=component_scores['standards'],
                missing_skills=list(sorted({s.name for s in skill_matrix.must_have} - set(matched_skills))),
                found_skills=sorted(list(set(matched_skills))), 
                raw_score=final_score
            )
        except Exception as e:
            logger.error(f"Error scoring CV {filename}: {e}")
            return CVScore(
                filename=filename, 
                standardized_score=0.0, 
                must_have_score=0.0, 
                nice_to_have_score=0.0, 
                seniority_level='Error', 
                semantic_score=0.0, 
                standards_score=0.0, 
                missing_skills=[], 
                found_skills=[]
            )

    def sync_cvs_with_chroma(self, cv_folder_path: str):
        cv_path = Path(cv_folder_path)
        if not cv_path.is_dir(): 
            raise FileNotFoundError(f"CV folder not found: {cv_folder_path}")
        
        docs_to_add, ids_to_add, metadatas_to_add = [], [], []
        for file_path in cv_path.glob("*.txt"):
            content = file_path.read_text(encoding='utf-8', errors='ignore')
            if not content.strip(): 
                continue
            doc_id = f"cv_{file_path.name}"
            docs_to_add.append(content)
            ids_to_add.append(doc_id)
            metadatas_to_add.append({"filename": file_path.name})
        
        if docs_to_add:
            embeddings = self.model.encode(docs_to_add, show_progress_bar=False).tolist()
            self.cv_collection.upsert(
                ids=ids_to_add, 
                documents=docs_to_add, 
                embeddings=embeddings, 
                metadatas=metadatas_to_add
            )

    def rank_cvs_with_rag(self, jd_text: str, retrieve_top_k: int = 50) -> List[CVScore]:
        skill_matrix = self.build_skill_matrix_from_jd(jd_text)
        if not skill_matrix.all_skills: 
            return []
        
        jd_embedding = self.model.encode([jd_text]).tolist()
        if self.cv_collection.count() == 0: 
            return []
        
        retrieved = self.cv_collection.query(
            query_embeddings=jd_embedding, 
            n_results=min(retrieve_top_k, self.cv_collection.count())
        )
        
        if not retrieved or not retrieved.get('ids') or not retrieved['ids'][0]: 
            return []
        
        with concurrent.futures.ThreadPoolExecutor() as executor:
            futures = [
                executor.submit(self.score_single_cv, doc, meta['filename'], jd_text, skill_matrix) 
                for doc, meta in zip(retrieved['documents'][0], retrieved['metadatas'][0]) 
                if doc and meta
            ]
            scores = [future.result() for future in concurrent.futures.as_completed(futures)]
        
        scores.sort(key=lambda x: x.standardized_score, reverse=True)
        return scores