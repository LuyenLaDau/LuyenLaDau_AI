"""
Script Tái tạo & Làm giàu Toàn diện Knowledge Base (data/knowledge_base.json)
Theo định dạng Enriched Q&A Record:
- ID chuẩn hóa: kb_qa_XXXXX
- Phân loại Danh mục (Category) & Lĩnh vực (Domain)
- Gán nhãn Vị trí Mục tiêu (Target Roles) tham chiếu từ synthetic_kb_jobs.json
- Phân cấp Độ khó / Cấp bậc (Level: Intern, Junior, Middle, Senior)
- Trích xuất Mảng Kỹ năng (Skills: React, Python, Spring Boot, SQL, ...)
- Tiêu chí Đánh giá / Chấm điểm (CV & Answer Rating Rubric)
- Nội dung Nén Đầy đủ (Content) tối ưu cho pgvector embedding
- Khối Metadata tương thích PostgreSQL JSONB
"""

import os
import sys
import json
import re
from typing import List, Dict, Any, Set, Tuple

# Reconfigure stdout for UTF-8
sys.stdout.reconfigure(encoding='utf-8')

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
JOBS_PATH = os.path.join(DATA_DIR, "job_role_benchmarks.json") if os.path.exists(os.path.join(DATA_DIR, "job_role_benchmarks.json")) else os.path.join(DATA_DIR, "synthetic_kb_jobs.json")
BACKUP_KB_PATH = os.path.join(DATA_DIR, "knowledge_base_backup.json")
OUTPUT_KB_PATH = os.path.join(DATA_DIR, "interview_qa_bank.json")
OUTPUT_LEGACY_KB_PATH = os.path.join(DATA_DIR, "knowledge_base.json")

# 1. Comprehensive Skill Definitions with Regex Patterns
SKILL_DEFINITIONS = [
    # Programming Languages & Frameworks
    ("Python", [r"\bpython\b", r"\bdjango\b", r"\bflask\b", r"\bfastapi\b", r"\bpandas\b", r"\bnumpy\b", r"\bpytest\b", r"\bpep8\b"]),
    ("Java", [r"\bjava\b", r"\bspring\b", r"\bspringboot\b", r"\bspring boot\b", r"\bhibernate\b", r"\bjpa\b", r"\bmaven\b", r"\bgradle\b", r"\bjvm\b"]),
    ("JavaScript", [r"\bjavascript\b", r"\bjs\b", r"\bes6\b", r"\bes2015\b", r"\becmascript\b", r"\bdom\b", r"\bevent loop\b", r"\bpromise\b"]),
    ("TypeScript", [r"\btypescript\b", r"\bts\b", r"\btyping\b", r"\binterfaces\b"]),
    ("React", [r"\breact\b", r"\breactjs\b", r"\breact\.js\b", r"\bredux\b", r"\bjsx\b", r"\btsx\b", r"\buseeffect\b", r"\busestate\b", r"\bhooks\b"]),
    ("Angular", [r"\bangular\b", r"\bangularjs\b", r"\brxjs\b", r"\bngrx\b"]),
    ("Vue.js", [r"\bvue\b", r"\bvuejs\b", r"\bvue\.js\b", r"\bpinia\b", r"\bvuex\b"]),
    ("Node.js", [r"\bnode\b", r"\bnodejs\b", r"\bnode\.js\b", r"\bexpress\b", r"\bnestjs\b", r"\bnpm\b", r"\byarn\b"]),
    ("C# / .NET", [r"\bc#\b", r"\b\.net\b", r"\bdotnet\b", r"\basp\.net\b", r"\bentity framework\b", r"\blinq\b"]),
    ("C++", [r"\bc\+\+\b", r"\bcpp\b", r"\bpointers?\b", r"\bmalloc\b", r"\bstl\b"]),
    ("PHP", [r"\bphp\b", r"\blaravel\b", r"\bsymfony\b", r"\bwordpress\b"]),
    ("Go", [r"\bgolang\b", r"\bgo language\b", r"\bgoroutines?\b", r"\bchannels?\b"]),
    ("Mobile Development", [r"\bmobile\b", r"\bandroid\b", r"\bios\b", r"\bflutter\b", r"\breact native\b", r"\bswift\b", r"\bkotlin\b"]),
    
    # Databases & Storage
    ("SQL & Relational Databases", [r"\bsql\b", r"\bdatabase\b", r"\bmysql\b", r"\bpostgresql\b", r"\bpostgres\b", r"\boracle\b", r"\bsql server\b", r"\bsqlite\b", r"\bacid\b", r"\btransactions?\b", r"\bindexing\b", r"\bforeign keys?\b", r"\bjoins?\b", r"\bnormalization\b"]),
    ("NoSQL Databases", [r"\bnosql\b", r"\bmongodb\b", r"\bredis\b", r"\bcassandra\b", r"\bdynamodb\b", r"\belasticsearch\b"]),
    
    # Web & Architecture
    ("HTML & CSS", [r"\bhtml\b", r"\bcss\b", r"\bcss3\b", r"\bhtml5\b", r"\bflexbox\b", r"\bgrid\b", r"\bsass\b", r"\bscss\b", r"\bresponsive\b"]),
    ("REST API & Microservices", [r"\brest\b", r"\brestful\b", r"\bapi\b", r"\bmicroservices?\b", r"\bgraphql\b", r"\bgrpc\b", r"\bjson\b", r"\bhttp\b", r"\bhttps\b"]),
    ("System Architecture & Design", [r"\bsystem design\b", r"\barchitecture\b", r"\bscalability\b", r"\bload balancer\b", r"\bcaching\b", r"\bmessage queue\b", r"\brabbitmq\b", r"\bkafka\b", r"\bdesign patterns?\b", r"\bsolid\b", r"\bhigh availability\b", r"\bconcurrency\b"]),
    
    # Algorithms & Core CS
    ("Data Structures & Algorithms", [r"\balgorithm\b", r"\bdata structures?\b", r"\bbinary search\b", r"\btime complexity\b", r"\bbig o\b", r"\bsorting\b", r"\btree\b", r"\bgraph\b", r"\blinked list\b", r"\bstack\b", r"\bqueue\b", r"\bheap\b", r"\bdynamic programming\b", r"\brecursion\b", r"\bhash table\b"]),
    
    # AI & Data
    ("Machine Learning & AI", [r"\bmachine learning\b", r"\bdeep learning\b", r"\bartificial intelligence\b", r"\bai\b", r"\bml\b", r"\bneural networks?\b", r"\bcnn\b", r"\brnn\b", r"\btransformer\b", r"\bllm\b", r"\bnlp\b", r"\bcomputer vision\b", r"\bgenerative\b", r"\boverfitting\b", r"\bsupervised\b", r"\bunsupervised\b", r"\breinforcement\b", r"\bpytorch\b", r"\btensorflow\b"]),
    ("Data Engineering & Big Data", [r"\bdata engineering\b", r"\bbig data\b", r"\bspark\b", r"\bhadoop\b", r"\betl\b", r"\bdata pipeline\b", r"\bdata warehouse\b", r"\bsnowflake\b", r"\bairflow\b"]),
    
    # DevOps & Infrastructure
    ("DevOps & Cloud Computing", [r"\bdevops\b", r"\baws\b", r"\bazure\b", r"\bgcp\b", r"\bdocker\b", r"\bkubernetes\b", r"\bk8s\b", r"\bci/cd\b", r"\bjenkins\b", r"\bterraform\b", r"\bansible\b", r"\blinux\b", r"\bbash\b", r"\bcloud\b"]),
    ("Cybersecurity", [r"\bsecurity\b", r"\bcybersecurity\b", r"\bencryption\b", r"\bauthentication\b", r"\bauthorization\b", r"\boauth\b", r"\bjwt\b", r"\bssl\b", r"\btls\b", r"\bvulnerability\b", r"\bowasp\b", r"\bcsrf\b", r"\bxss\b"]),
    
    # Software Engineering & Management
    ("Agile & Software Engineering", [r"\bagile\b", r"\bscrum\b", r"\bkanban\b", r"\bsprint\b", r"\bwaterfall\b", r"\bcode review\b", r"\bunit test\b", r"\btesting\b", r"\btdd\b", r"\bgit\b", r"\bversion control\b", r"\bsdlc\b"]),
    ("HR & Behavioral", [r"\bconflict\b", r"\bteamwork\b", r"\bleadership\b", r"\bcommunication\b", r"\bstrengths\b", r"\bweaknesses\b", r"\bmotivation\b", r"\bcareer goals\b", r"\bchallenging situation\b"])
]

# 2. Skill to Candidate Target Roles Mapping
SKILL_TO_ROLES = {
    "Python": ["Python Developer", "Backend Engineer", "Data Scientist", "AI Engineer", "Software Engineer"],
    "Java": ["Java Developer", "Backend Engineer", "Software Engineer", "Enterprise Application Developer"],
    "JavaScript": ["Frontend Developer", "Fullstack Developer", "JavaScript Engineer", "Web Developer"],
    "TypeScript": ["Frontend Developer", "Fullstack Developer", "TypeScript Engineer"],
    "React": ["React Developer", "Frontend Developer", "Fullstack Developer", "Web Developer"],
    "Angular": ["Angular Developer", "Frontend Developer", "Fullstack Developer"],
    "Vue.js": ["Vue.js Developer", "Frontend Developer", "Fullstack Developer"],
    "Node.js": ["Node.js Developer", "Backend Engineer", "Fullstack Developer"],
    "C# / .NET": [".NET Developer", "C# Developer", "Backend Engineer", "Software Engineer"],
    "C++": ["C++ Developer", "Systems Software Engineer", "Embedded Software Engineer"],
    "PHP": ["PHP Developer", "Laravel Developer", "Web Developer"],
    "Go": ["Go Developer", "Backend Engineer", "Cloud Engineer"],
    "Mobile Development": ["Mobile Developer", "Android Developer", "iOS Developer", "Flutter Developer"],
    "SQL & Relational Databases": ["Database Administrator", "Backend Engineer", "Data Engineer", "Software Engineer"],
    "NoSQL Databases": ["Backend Engineer", "Database Engineer", "Data Engineer"],
    "HTML & CSS": ["Frontend Developer", "UI/UX Developer", "Web Developer"],
    "REST API & Microservices": ["Backend Engineer", "Microservices Engineer", "Fullstack Developer", "System Architect"],
    "System Architecture & Design": ["System Architect", "Senior Backend Engineer", "Lead Engineer", "Solutions Architect"],
    "Data Structures & Algorithms": ["Software Engineer", "Backend Engineer", "Algorithm Engineer", "Fullstack Developer"],
    "Machine Learning & AI": ["Machine Learning Engineer", "AI Engineer", "Data Scientist", "NLP Specialist"],
    "Data Engineering & Big Data": ["Data Engineer", "Big Data Developer", "ETL Developer", "Data Platform Engineer"],
    "DevOps & Cloud Computing": ["DevOps Engineer", "Cloud Engineer", "SRE", "Infrastructure Engineer", "Platform Engineer"],
    "Cybersecurity": ["Security Engineer", "Cybersecurity Specialist", "DevSecOps Engineer", "Information Security Analyst"],
    "Agile & Software Engineering": ["Software Engineer", "Scrum Master", "Project Manager", "Fullstack Developer", "Tech Lead"],
    "HR & Behavioral": ["All Roles", "Software Engineer", "Team Lead", "Project Manager"]
}

def extract_skills_and_category(question: str, answer: str, domain: str) -> Tuple[List[str], str]:
    text = f"{domain} {question} {answer}".lower()
    matched_skills = []
    
    # Specific domain matching
    domain_clean = domain.strip().title() if domain else ""
    if domain_clean and domain_clean.lower() not in ("general tech", "technical", "software engineering", ""):
        matched_skills.append(domain_clean)
        
    for skill_name, patterns in SKILL_DEFINITIONS:
        for pat in patterns:
            if re.search(pat, text, re.IGNORECASE):
                if skill_name not in matched_skills:
                    matched_skills.append(skill_name)
                break
                
    if not matched_skills:
        matched_skills = ["Software Engineering Principles", "General Problem Solving"]
        
    # Determine Category
    if "HR & Behavioral" in matched_skills or "conflict" in text or "team" in text and "interview" in text:
        category = "HR & Behavioral"
    elif "System Architecture & Design" in matched_skills:
        category = "System Architecture & Design"
    elif "Data Structures & Algorithms" in matched_skills:
        category = "Algorithms & Data Structures"
    elif "Machine Learning & AI" in matched_skills or "Data Engineering & Big Data" in matched_skills:
        category = "AI & Data Science"
    elif "DevOps & Cloud Computing" in matched_skills or "Cybersecurity" in matched_skills:
        category = "DevOps, Cloud & Security"
    elif any(s in matched_skills for s in ["React", "Angular", "Vue.js", "JavaScript", "TypeScript", "HTML & CSS"]):
        category = "Frontend Engineering"
    elif any(s in matched_skills for s in ["Java", "Python", "Node.js", "C# / .NET", "Go", "SQL & Relational Databases", "REST API & Microservices"]):
        category = "Backend Engineering"
    else:
        category = "Technical Knowledge"
        
    return matched_skills, category

def infer_seniority_level(question: str, answer: str, skills: List[str]) -> str:
    text = f"{question} {answer}".lower()
    
    # Senior / Lead signals
    senior_patterns = [
        r"\barchitecture\b", r"\bmicroservices?\b", r"\bscalability\b", r"\bdistributed\b",
        r"\bhigh availability\b", r"\btrade-?offs?\b", r"\bdesign patterns?\b", r"\bconcurrency\b",
        r"\bload balancing\b", r"\bdisaster recovery\b", r"\boptimiz(e|ation) at scale\b",
        r"\bgovernance\b", r"\bsecurity posture\b", r"\bperformance tuning\b"
    ]
    
    # Middle signals
    middle_patterns = [
        r"\boptimiz\w+\b", r"\brefactor\w+\b", r"\bindexing\b", r"\bunit test\w+\b",
        r"\bci/cd\b", r"\brest api\b", r"\bjwt\b", r"\bdependency injection\b", r"\bstate management\b",
        r"\bdecorat(or|ion)\b", r"\bclosure\b", r"\bpolymorphism\b", r"\bdocker\b", r"\bpipeline\b",
        r"\bmemory management\b", r"\basync\b", r"\bmiddleware\b"
    ]
    
    # Entry / Junior signals
    junior_patterns = [
        r"\bwhat is\b", r"\bwhat are\b", r"\bdefine\b", r"\bdifference between\b",
        r"\bexplain the concept\b", r"\bhow to use\b", r"\bpurpose of\b", r"\bbasics?\b",
        r"\bsyntax\b", r"\blist the\b", r"\btypes of\b"
    ]
    
    if any(re.search(p, text) for p in senior_patterns) or "System Architecture & Design" in skills:
        return "Senior"
    elif any(re.search(p, text) for p in middle_patterns):
        return "Middle"
    elif any(re.search(p, text) for p in junior_patterns):
        return "Junior"
    else:
        return "Junior"

def map_target_roles(skills: List[str], all_job_roles: List[str]) -> List[str]:
    roles = []
    
    for s in skills:
        if s in SKILL_TO_ROLES:
            for r in SKILL_TO_ROLES[s]:
                if r not in roles:
                    roles.append(r)
                    
    # Fuzzy match with all_job_roles
    skills_joined = " ".join(skills).lower()
    for job_role in all_job_roles:
        if len(roles) >= 5:
            break
        role_lower = job_role.lower()
        if any(w in role_lower for w in ["developer", "engineer", "specialist"]):
            if any(s.lower() in role_lower for s in skills):
                if job_role not in roles:
                    roles.append(job_role)
                    
    if not roles or "All Roles" in roles:
        return ["Software Engineer", "Backend Developer", "Frontend Developer", "Fullstack Developer"]
        
    return roles[:5]

def generate_rating_rubric(question: str, answer: str, level: str, skills: List[str], category: str) -> str:
    key_skills = ", ".join(skills[:3])
    if level == "Senior":
        return (
            f"Đánh giá ứng viên cấp Senior ({key_skills}): "
            f"Yêu cầu hiểu rõ bản chất kiến trúc, so sánh trade-off giữa các giải pháp kỹ thuật, "
            f"và giải thích được tính mở rộng (scalability), độ tin cậy và khả năng chịu tải thực tế."
        )
    elif level == "Middle":
        return (
            f"Đánh giá ứng viên cấp Middle ({key_skills}): "
            f"Yêu cầu nắm vững lý thuyết cốt lõi, giải thích rành mạch cơ chế hoạt động, "
            f"và đưa ra ví dụ triển khai hoặc giải pháp tối ưu code/truy vấn trong dự án thực tế."
        )
    else:
        return (
            f"Đánh giá ứng viên cấp Junior/Intern ({key_skills}): "
            f"Yêu cầu nắm vững định nghĩa, phân biệt chính xác các khái niệm nền tảng, "
            f"và thể hiện tư duy lập trình logic, sẵn sàng học hỏi."
        )

def main():
    print("=== BẮT ĐẦU TÁI TẠO DỮ LIỆU KNOWLEDGE_BASE.JSON (ENRICHED Q&A) ===")
    
    # 1. Load job titles for taxonomy mapping
    all_job_roles = []
    if os.path.exists(JOBS_PATH):
        try:
            with open(JOBS_PATH, "r", encoding="utf-8") as f:
                jobs_data = json.load(f)
            all_job_roles = [j.get("target_role_name") for j in jobs_data if j.get("target_role_name")]
            print(f"-> Đã nạp {len(all_job_roles)} vị trí công việc từ synthetic_kb_jobs.json")
        except Exception as e:
            print(f"[Warning] Không thể nạp synthetic_kb_jobs.json: {e}")
            
    # 2. Load raw questions from backup or current knowledge_base
    input_path = BACKUP_KB_PATH if os.path.exists(BACKUP_KB_PATH) else OUTPUT_KB_PATH
    if not os.path.exists(input_path):
        print(f"[Error] Không tìm thấy tệp dữ liệu nguồn: {input_path}")
        return
        
    print(f"-> Đang nạp danh sách câu hỏi từ {input_path}...")
    with open(input_path, "r", encoding="utf-8") as f:
        raw_items = json.load(f)
    print(f"-> Đã nạp {len(raw_items)} câu hỏi cần làm giàu.")

    enriched_kb = []
    for idx, item in enumerate(raw_items):
        source = item.get("source", "Interview_Knowledge_Base")
        domain = item.get("domain", "General Tech").strip()
        q = item.get("question", "").strip()
        a = item.get("answer", "").strip()
        
        if not q or not a:
            continue
            
        # 1. Extract skills and domain category
        skills, category = extract_skills_and_category(q, a, domain)
        
        # 2. Determine Seniority Level
        level = infer_seniority_level(q, a, skills)
        
        # 3. Map Target Roles
        target_roles = map_target_roles(skills, all_job_roles)
        
        # 4. Generate Objective Answer Rating Rubric
        rubric = generate_rating_rubric(q, a, level, skills, category)
        
        # 5. Build High-Density RAG Content String
        roles_str = ", ".join(target_roles[:3])
        skills_str = ", ".join(skills[:5])
        content_str = (
            f"Loại tri thức: Câu hỏi Phỏng vấn & Đáp án Chuẩn\n"
            f"Vị trí áp dụng: {roles_str}\n"
            f"Cấp độ: {level} | Danh mục: {category}\n"
            f"Kỹ năng đánh giá: {skills_str}\n"
            f"Câu hỏi phỏng vấn: {q}\n"
            f"Đáp án chuẩn: {a}\n"
            f"Tiêu chí chấm điểm: {rubric}"
        )
        
        record_id = f"kb_qa_{idx + 1:05d}"
        
        record = {
            "id": record_id,
            "record_type": "question_answer",
            "source": source,
            "category": category,
            "domain": domain,
            "target_roles": target_roles,
            "level": level,
            "skills": skills,
            "question": q,
            "answer": a,
            "cv_rating_rubric": rubric,
            "content": content_str,
            "metadata": {
                "id": record_id,
                "record_type": "question_answer",
                "category": category,
                "domain": domain,
                "level": level,
                "skills": skills,
                "target_roles": target_roles
            }
        }
        enriched_kb.append(record)
        
    print(f"-> Hoàn tất xử lý và làm giàu {len(enriched_kb)} bản ghi Q&A.")
    
    # 6. Save to data/interview_qa_bank.json & data/knowledge_base.json
    print(f"-> Đang ghi dữ liệu mới ra {OUTPUT_KB_PATH} và {OUTPUT_LEGACY_KB_PATH}...")
    with open(OUTPUT_KB_PATH, "w", encoding="utf-8") as f:
        json.dump(enriched_kb, f, ensure_ascii=False, indent=2)
    with open(OUTPUT_LEGACY_KB_PATH, "w", encoding="utf-8") as f:
        json.dump(enriched_kb, f, ensure_ascii=False, indent=2)
        
    print(f"=== THÀNH CÔNG! ĐÃ TÁI TẠO FILE: {OUTPUT_KB_PATH} ===")
    print(f"Tổng số bản ghi: {len(enriched_kb)}")
    print(f"Kích thước file: {os.path.getsize(OUTPUT_KB_PATH) / (1024*1024):.2f} MB")

if __name__ == "__main__":
    main()
