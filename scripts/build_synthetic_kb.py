import json
import re
import pandas as pd
from pathlib import Path

CSV_PATH = Path("data/new_jobs.csv")
STANDARDIZED_JSON_PATH = Path("data/job_role_benchmarks.json")
OUTPUT_JSON_PATH = Path("data/synthetic_kb_jobs.json")

# Standard acronym map for clean title & skill formatting
ACRONYM_FORMAT = {
    'AWS': 'AWS', 'GCP': 'GCP', 'AZURE': 'Azure', 'AI': 'AI', 'ML': 'ML',
    'IOS': 'iOS', 'ANDROID': 'Android', 'SQL': 'SQL', 'PHP': 'PHP', 'C#': 'C#',
    '.NET': '.NET', 'NET': '.NET', 'UI': 'UI', 'UX': 'UX', 'UI/UX': 'UI/UX',
    'UX/UI': 'UX/UI', 'SEO': 'SEO', 'GIS': 'GIS', 'ERP': 'ERP', 'SAP': 'SAP',
    'IT': 'IT', 'IOT': 'IoT', 'CI/CD': 'CI/CD', 'API': 'API', 'VFX': 'VFX',
    'TD': 'TD', 'CIO': 'CIO', 'CTO': 'CTO', 'ELK': 'ELK', 'SRE': 'SRE',
    'REST': 'REST', 'ETL': 'ETL', 'SDK': 'SDK', 'QA': 'QA', 'CNC': 'CNC',
    'NLP': 'NLP', 'DBA': 'DBA', 'BI': 'BI', 'IAM': 'IAM', '2D': '2D', '3D': '3D',
    'FX': 'FX', 'HTML': 'HTML', 'CSS': 'CSS', 'JS': 'JavaScript',
    'DEVOPS': 'DevOps', 'DEVSECOPS': 'DevSecOps', 'INFOSEC': 'InfoSec'
}

def clean_target_role_name(raw_title: str) -> str:
    title = str(raw_title).strip()
    title = re.sub(r'[€\ufffd\x80-\xff]', '-', title)
    title = re.sub(r'\s+', ' ', title)
    
    words = title.split()
    cleaned_words = []
    for w in words:
        w_clean = w.strip('(),.-')
        w_upper = w_clean.upper()
        
        if '/' in w:
            parts = w.split('/')
            norm_parts = []
            for p in parts:
                p_up = p.upper().strip('(),.-')
                norm_parts.append(ACRONYM_FORMAT.get(p_up, p.capitalize()))
            cleaned_words.append('/'.join(norm_parts))
        elif w_upper in ACRONYM_FORMAT:
            prefix = w[:len(w) - len(w.lstrip('('))]
            suffix = w[len(w.rstrip(')')):]
            cleaned_words.append(f"{prefix}{ACRONYM_FORMAT[w_upper]}{suffix}")
        elif w_upper.startswith('SR.'):
            rest = w[3:].capitalize()
            cleaned_words.append(f"Senior {rest}")
        elif w_upper.startswith('SR') and len(w) > 2:
            rest = w[2:].lstrip('.').capitalize()
            cleaned_words.append(f"Senior {rest}")
        elif w_upper in ('SR', 'SR.'):
            cleaned_words.append('Senior')
        elif w_upper in ('JR', 'JR.'):
            cleaned_words.append('Junior')
        elif w_upper == 'PRINCIPLE':
            cleaned_words.append('Principal')
        else:
            prefix = w[:len(w) - len(w.lstrip('('))]
            suffix = w[len(w.rstrip(')')):]
            body = w[len(prefix):len(w)-len(suffix)] if len(suffix) > 0 else w[len(prefix):]
            cleaned_words.append(f"{prefix}{body.capitalize()}{suffix}")
            
    res = ' '.join(cleaned_words)
    res = re.sub(r'\bSr\.\b', 'Senior', res, flags=re.IGNORECASE)
    res = re.sub(r'\bSenior\.Leader\b', 'Senior Leader', res, flags=re.IGNORECASE)
    res = re.sub(r'\bPrinciple\b', 'Principal', res, flags=re.IGNORECASE)
    res = re.sub(r'\bDevops\b', 'DevOps', res, flags=re.IGNORECASE)
    res = re.sub(r'\bDevsecops\b', 'DevSecOps', res, flags=re.IGNORECASE)
    return res.strip()

def clean_skills(raw_skills: str, role_name: str) -> list:
    if not isinstance(raw_skills, str) or not raw_skills.strip():
        return [role_name, "Technical Problem Solving", "System Architecture"]
    
    items = re.split(r'[,;]', raw_skills)
    cleaned = []
    for item in items:
        s = item.strip()
        if s:
            s_upper = s.upper()
            if s_upper in ACRONYM_FORMAT:
                s = ACRONYM_FORMAT[s_upper]
            cleaned.append(s)
            
    seen = set()
    deduped = []
    for s in cleaned:
        if s.lower() not in seen:
            seen.add(s.lower())
            deduped.append(s)
            
    return deduped

def categorize_domain(role_name: str, skills: list) -> str:
    name_lower = role_name.lower()
    skills_lower = [s.lower() for s in skills]
    
    if any(k in name_lower for k in ['ai', 'artificial intelligence', 'machine learning', 'ml', 'data', 'nlp', 'bi', 'analytics']):
        return "data_ai"
    elif any(k in name_lower for k in ['devops', 'cloud', 'aws', 'azure', 'gcp', 'docker', 'kubernetes', 'ansible', 'sre', 'network', 'system admin', 'linux', 'unix', 'infrastructure']):
        return "devops_cloud"
    elif any(k in name_lower for k in ['security', 'infosec', 'cyber', 'penetration', 'fortify', 'falco', 'iam']):
        return "security"
    elif any(k in name_lower for k in ['ui', 'ux', 'design', 'animator', 'vfx', 'artist', 'graphics', 'storyboard', 'rigging', 'motion', 'compositor', 'multimedia']):
        return "design_media"
    elif any(k in name_lower for k in ['manager', 'director', 'lead', 'chief', 'head', 'officer', 'cio', 'cto', 'scrum', 'agile', 'product manager', 'project manager', 'portfolio']):
        return "management"
    elif any(k in name_lower for k in ['android', 'ios', 'mobile', 'frontend', 'front end', 'web developer', 'react', 'angular', 'vue', 'html', 'css', 'javascript']):
        return "frontend_mobile"
    else:
        return "software_engineering"

def build_level_breakdown(role_name: str, domain: str, skills: list) -> dict:
    base_skills = skills if skills else [role_name]
    top_skill = base_skills[0] if base_skills else role_name
    second_skill = base_skills[1] if len(base_skills) > 1 else "Core Methodologies"
    
    # Check if title itself restricts the level range
    name_lower = role_name.lower()
    
    # Default level tiers
    tiers = ["Intern", "Junior", "Middle", "Senior", "Lead / Architect"]
    
    breakdown = {}
    
    # 1. INTERN / ENTRY LEVEL
    breakdown["Intern"] = {
        "experience_years": "0 - 1 years (Fresher / Student)",
        "required_skills": [
            f"Fundamental concepts of {top_skill}",
            f"Basic understanding of {second_skill}",
            "Basic Git version control (clone, commit, push)",
            "Problem-solving & logical thinking basics"
        ],
        "responsibilities": [
            f"Assist senior engineers with basic {role_name} tasks and bug fixes",
            "Learn codebase structure, project standards, and development workflows",
            "Write basic documentation and unit test cases"
        ],
        "cv_rating_rubric": f"Evaluated on academic or personal projects involving {top_skill}, solid foundational knowledge, and eager learning attitude."
    }
    
    # 2. JUNIOR
    breakdown["Junior"] = {
        "experience_years": "1 - 2 years",
        "required_skills": base_skills[:3] + [
            "Unit testing & basic debugging",
            "REST API integration & JSON handling",
            "Git branching workflows (Feature branches, Pull Requests)"
        ],
        "responsibilities": [
            f"Implement routine features and services for {role_name}",
            "Write clean, maintainable code following team guidelines",
            "Fix bugs, perform basic unit/integration testing, and participate in code reviews"
        ],
        "cv_rating_rubric": f"Evaluated on 1-2 years hands-on usage of {top_skill}, ability to deliver assigned features independently, and clean coding practices."
    }
    
    # 3. MIDDLE
    breakdown["Middle"] = {
        "experience_years": "3 - 5 years",
        "required_skills": base_skills + [
            "Performance optimization & refactoring",
            "Database/system design and query optimization",
            "Automated CI/CD workflows & containerization (Docker)",
            "Security best practices & error monitoring"
        ],
        "responsibilities": [
            f"Take ownership of core modules and features in {role_name}",
            "Optimize code performance, resolve complex technical bugs, and streamline workflows",
            "Conduct peer code reviews and mentor junior developers",
            "Collaborate with product and cross-functional teams to define task specifications"
        ],
        "cv_rating_rubric": f"Evaluated on 3-5 years experience, full module ownership, proven performance optimization results, and strong domain problem solving."
    }
    
    # 4. SENIOR
    breakdown["Senior"] = {
        "experience_years": "5 - 8 years",
        "required_skills": base_skills + [
            "Advanced System Architecture & Scalability",
            "Microservices / Modular System Design",
            "Distributed Systems, Caching, and Asynchronous Processing",
            "CI/CD Pipeline Automation, Infrastructure as Code, and Cloud Deployment",
            "Technical Leadership & Code Quality Enforcement"
        ],
        "responsibilities": [
            f"Lead architectural and technical decisions for {role_name} systems",
            "Design scalable, high-availability architecture and prevent system bottlenecks",
            "Establish engineering standards, automated testing frameworks, and security protocols",
            "Mentor Junior and Middle engineers and drive technical innovation"
        ],
        "cv_rating_rubric": f"Evaluated on 5-8 years experience, high-concurrency or enterprise scale achievements, architecture design, and technical leadership."
    }
    
    # 5. LEAD / ARCHITECT
    breakdown["Lead / Architect"] = {
        "experience_years": "8+ years",
        "required_skills": [
            "Enterprise Platform Architecture & System Strategy",
            "High Availability, Disaster Recovery & Multi-Region Design",
            "Domain-Driven Design (DDD) & Strategic Tech Stack Selection",
            "Cloud Security Governance, Infrastructure as Code & DevOps Strategy",
            "Cost Optimization, Tech Debt Governance & Executive Alignment"
        ],
        "responsibilities": [
            f"Define overall technical vision, architecture blueprints, and roadmap for {role_name}",
            "Align technical solutions with business goals, security requirements, and budget constraints",
            "Govern enterprise technical standards, code quality, and technical debt",
            "Provide strategic leadership to engineering leads and cross-functional teams"
        ],
        "cv_rating_rubric": f"Evaluated on 8+ years strategic leadership, enterprise platform architecture from scratch, tech debt governance, and proven business impact."
    }
    
    return breakdown

def generate_consolidated_job_description(role_name: str, skills: list, base_desc: str, level_breakdown: dict) -> str:
    skills_str = ", ".join(skills) if skills else "core domain tools"
    
    sections = [
        f"Role Title: {role_name}",
        f"Target Seniority Levels: Intern, Junior, Middle, Senior, Lead / Architect\n",
        f"1. Role Overview & Objective:",
        f"{base_desc} As a {role_name}, the candidate is evaluated against level-specific technical criteria and operational responsibilities.\n",
        f"2. Core Domain Stack:",
        f"{skills_str}\n",
        f"3. Level-by-Level Benchmark Standards:"
    ]
    
    for lvl, info in level_breakdown.items():
        sections.append(
            f"[{lvl} Level ({info['experience_years']})]\n"
            f"- Required Skills: {', '.join(info['required_skills'])}\n"
            f"- Primary Responsibilities: {'; '.join(info['responsibilities'])}\n"
            f"- Evaluation Rubric: {info['cv_rating_rubric']}\n"
        )
        
    return "\n".join(sections)

def main():
    print(f"Reading {CSV_PATH}...")
    df = pd.read_csv(CSV_PATH)
    
    synthetic_kb = []
    
    for idx, row in df.iterrows():
        raw_title = row['Job Title']
        raw_skills = row['Skills']
        raw_desc = str(row['Job Description']).strip()
        
        target_role_name = clean_target_role_name(raw_title)
        skills = clean_skills(raw_skills, target_role_name)
        domain = categorize_domain(target_role_name, skills)
        
        level_breakdown = build_level_breakdown(target_role_name, domain, skills)
        job_description = generate_consolidated_job_description(target_role_name, skills, raw_desc, level_breakdown)
        
        kb_item = {
            "target_role_name": target_role_name,
            "overall_skills": skills,
            "level_requirements": level_breakdown,
            "job_description": job_description
        }
        synthetic_kb.append(kb_item)
        
    print(f"Processed {len(synthetic_kb)} roles into level-differentiated objects.")
    
    with open(STANDARDIZED_JSON_PATH, 'w', encoding='utf-8') as f:
        json.dump(synthetic_kb, f, ensure_ascii=False, indent=2)
    with open(OUTPUT_JSON_PATH, 'w', encoding='utf-8') as f:
        json.dump(synthetic_kb, f, ensure_ascii=False, indent=2)
        
    print(f"Successfully saved KB benchmarks to {STANDARDIZED_JSON_PATH} and {OUTPUT_JSON_PATH}")

if __name__ == '__main__':
    main()
