import json
import os
from datetime import datetime, timezone
from pathlib import Path
import requests

OUTPUT_PATH = Path("data/daily_alerts.json")


def fetch_openfda_recalls(limit: int = 12) -> list[dict]:
    """OpenFDA Drug Enforcement API에서 온도·안정성·역가 관련 실제 의약품 리콜 수집"""
    url = "https://api.fda.gov/drug/enforcement.json"
    params = {
        "search": 'reason_for_recall:("temperature" OR "stability" OR "potency" OR "subpotent" OR "storage")',
        "sort": "report_date:desc",
        "limit": limit,
    }
    resp = requests.get(url, params=params, timeout=20)
    resp.raise_for_status()
    results = resp.json().get("results", [])

    parsed = []
    for item in results:
        reason = item.get("reason_for_recall", "")
        # 리콜 사유 기반 자동 카테고리 태깅
        reason_lower = reason.lower()
        tags = []
        if "temperature" in reason_lower or "storage" in reason_lower:
            tags.append("콜드체인·보관온도")
        if "stability" in reason_lower or "degradation" in reason_lower:
            tags.append("안정성 일탈")
        if "potency" in reason_lower or "subpotent" in reason_lower:
            tags.append("역가 저하")
        if not tags:
            tags.append("품질·규격 일탈")

        parsed.append({
            "recall_number": item.get("recall_number", "N/A"),
            "report_date": item.get("report_date", ""),
            "classification": item.get("classification", "N/A"),
            "status": item.get("status", "N/A"),
            "recalling_firm": item.get("recalling_firm", "Unknown"),
            "product_description": item.get("product_description", "")[:220],
            "reason_for_recall": reason,
            "tags": tags,
        })
    return parsed


def fetch_pubmed_papers(limit: int = 10) -> list[dict]:
    """PubMed E-utilities API에서 단백질 열안정성 및 바이오공정 일탈 최신 논문 수집"""
    search_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    search_params = {
        "db": "pubmed",
        "term": '(protein thermal stability[Title/Abstract]) OR (monoclonal antibody stability[Title/Abstract]) OR (bioprocess deviation[Title/Abstract])',
        "retmax": limit,
        "sort": "pub+date",
        "retmode": "json",
    }
    search_resp = requests.get(search_url, params=search_params, timeout=20)
    search_resp.raise_for_status()
    id_list = search_resp.json().get("esearchresult", {}).get("idlist", [])
    if not id_list:
        return []

    summary_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
    summary_params = {
        "db": "pubmed",
        "id": ",".join(id_list),
        "retmode": "json",
    }
    summary_resp = requests.get(summary_url, params=summary_params, timeout=20)
    summary_resp.raise_for_status()
    result_map = summary_resp.json().get("result", {})

    papers = []
    for pmid in id_list:
        info = result_map.get(pmid, {})
        authors = [a.get("name", "") for a in info.get("authors", [])[:3]]
        papers.append({
            "pmid": pmid,
            "title": info.get("title", ""),
            "journal": info.get("fulljournalname") or info.get("source", ""),
            "pubdate": info.get("pubdate", ""),
            "authors": ", ".join(authors),
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        })
    return papers


def summarize_with_groq(recalls: list[dict], papers: list[dict]) -> str | None:
    """GROQ_API_KEY가 설정된 경우에만 현업용 한국어 핵심 브리핑 생성"""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return None

    recall_lines = "\n".join(
        f"- [{r['classification']}] {r['recalling_firm']}: {r['reason_for_recall'][:140]}"
        for r in recalls[:5]
    )
    paper_lines = "\n".join(
        f"- {p['title']} ({p['journal']}, {p['pubdate']})"
        for p in papers[:5]
    )
    prompt = (
        "바이오 의약품 공정·품질(QA/QC)·콜드체인 실무자를 위해 아래 최신 OpenFDA 리콜과 PubMed 논문을 "
        "한국어 3줄 브리핑(① 주요 일탈 트렌드 ② 공정·물류 시사점 ③ 주목할 연구 키워드)으로 요약해줘.\n\n"
        f"[OpenFDA 리콜]\n{recall_lines}\n\n[PubMed 논문]\n{paper_lines}"
    )

    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": "llama-3.3-70b-versatile",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
            "max_tokens": 400,
        },
        timeout=30,
    )
    if resp.status_code != 200:
        return None
    return resp.json()["choices"][0]["message"]["content"].strip()


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    recalls = fetch_openfda_recalls()
    papers = fetch_pubmed_papers()
    briefing = summarize_with_groq(recalls, papers)

    payload = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "stats": {
            "total_recalls": len(recalls),
            "class_1_count": sum(1 for r in recalls if r["classification"] == "Class I"),
            "class_2_count": sum(1 for r in recalls if r["classification"] == "Class II"),
            "total_papers": len(papers),
        },
        "ai_briefing": briefing,
        "openfda_recalls": recalls,
        "pubmed_papers": papers,
    }

    OUTPUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[완료] OpenFDA 리콜 {len(recalls)}건, PubMed 논문 {len(papers)}건 -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()