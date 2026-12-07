"""checks/report_card.py — stage_Rk.json → 아티팩트 "제거 작업" 섹션 HTML 조각.

사용: python checks/report_card.py R1 [--excerpt checks/_golden/excerpt_R1.html] [--commit abc1234] [--note "..."]
      python checks/report_card.py --progress            # 진행 표만
출력은 stdout(HTML). 아티팩트 반영은 edit_version으로 한다.
"""

from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _lib as L  # noqa: E402

GROUP_NAMES = {"S": "정적", "U": "단위(합성 배치)", "C": "체크포인트 재현(단계 0 run 6개)", "T": "학습 재현(14에폭)",
               "E": "파이프라인 실행", "D": "하류 스크립트", "X": "Step 4 추출 재실행", "H": "무결성"}
TITLES = {
    "R0": "자기완결화 + 기준값 저장", "R1": "분류기 제거", "R2": "7_kernel + 결합 다중공선성 제거",
    "R3": "6_synergy + 시너지 다중공선성 제거", "R4": "5_interaction(공유 게이트) 제거", "R5": "정리",
    "R6": "폴더 번호 재정렬", "R7": "세그멘터 정리 + 모델 잔재 제거",
    "R8": "안 쓰이는 로직 정리",
    "R9": "꺼진 실험 토글·망가진 도구 정리",
    "R10": "쓰이지 않는 코드 삭제",
    "R11": "옛 이름과 문구 정리",
    "R12": "논문 용어에 맞춘 이름",
}
e = html.escape


def commit_of(stage: str) -> str:
    import subprocess
    return subprocess.run(["git", "log", "--format=%h", "-1", "--grep", f"^{stage}:"], cwd=str(L.ROOT),
                          capture_output=True, text=True).stdout.strip()


def progress() -> str:
    led = L.load_json(L.GOLDEN / "ledger.json") if (L.GOLDEN / "ledger.json").exists() else {}
    rows = []
    for s in L.STAGES:
        r = led.get(s)
        st = '<span class="pill okp">통과</span>' if r else '<span class="pill next">대기</span>'
        n = f'{r["n_items"]}개' if r else ""
        t = f'{r["elapsed_s"] / 60:.1f}분' if r else ""
        c = commit_of(s) if r else ""
        rows.append(f'<tr><td class="k mono">{s}</td><td>{e(TITLES[s])}</td><td>{st}</td>'
                    f'<td class="num">{n}</td><td class="num">{t}</td><td class="num mono">{e(c)}</td></tr>')
    return ('<!--removal-progress--><div class="tbl"><table><thead><tr><th>단계</th><th>내용</th><th>상태</th>'
            '<th class="num">검증 항목</th><th class="num">검증 시간</th><th class="num">커밋</th></tr></thead><tbody>'
            + "".join(rows) + "</tbody></table></div><!--/removal-progress-->")


def card(stage: str, excerpt: str, commit: str, note: str) -> str:
    rep = L.load_json(L.GOLDEN / f"stage_{stage}.json")
    files = rep["changed_files"]
    tot_add = sum(int(f["add"]) for f in files if f["add"].isdigit())
    tot_del = sum(int(f["del"]) for f in files if f["del"].isdigit())
    frows = "".join(
        f'<tr><td class="mono">{e(f["file"])}</td><td class="num add">+{e(f["add"])}</td>'
        f'<td class="num del">−{e(f["del"])}</td></tr>' for f in sorted(files, key=lambda x: x["file"]))
    groups = rep["groups"]
    def _t(g):
        if g == "E":
            return "T에 포함"
        return f'{rep["timing_s"].get("T/E" if g == "T" else g, 0) / 60:.1f}분'
    grows = "".join(
        f'<tr><td class="k">{g} {e(GROUP_NAMES.get(g, g))}</td><td class="num">{groups[g][0]}/{groups[g][1]}</td>'
        f'<td class="num">{_t(g)}</td></tr>' for g in "SUXCTEDH" if g in groups)
    items = "".join(
        f'<tr><td class="mono">{e(i["id"])}</td><td>{e(i["name"])}</td>'
        f'<td>{"정보" if i["info"] else ("통과" if i["ok"] else "실패")}</td>'
        f'<td class="sub">{e(i["detail"][:160]) if i["detail"] not in ("[]", "{}") else ""}</td></tr>'
        for i in rep["items"])
    n_items = len([i for i in rep["items"] if not i["info"]])
    status = '<span class="pill okp">통과</span>' if rep["ok"] else '<span class="pill wait">실패</span>'
    return f'''<div class="rcard" id="removal-{stage.lower()}">
  <div class="snip-h"><b>{stage} · {e(TITLES[stage])}</b>{status}<span class="tag">검증 {n_items}개 · {rep["elapsed_s"] / 60:.1f}분</span><span class="loc">커밋 {e(commit)}</span></div>
  {f"<p>{note}</p>" if note else ""}
  <h3>바뀐 파일 ({len(files)}개, +{tot_add} −{tot_del})</h3>
  <details><summary>파일 목록 펼치기</summary><div class="tbl"><table><thead><tr><th>파일</th><th class="num">추가</th><th class="num">삭제</th></tr></thead><tbody>{frows}</tbody></table></div></details>
  {excerpt}
  <h3>검증 결과 — 항목 {n_items}개 전부 {"통과" if rep["ok"] else "통과 못 함"}</h3>
  <div class="tbl"><table><thead><tr><th>묶음</th><th class="num">통과</th><th class="num">시간</th></tr></thead><tbody>{grows}</tbody></table></div>
  <details><summary>항목별 결과 펼치기</summary><div class="tbl"><table><thead><tr><th>ID</th><th>항목</th><th>결과</th><th>비고</th></tr></thead><tbody>{items}</tbody></table></div></details>
</div>'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", nargs="?")
    ap.add_argument("--excerpt", default=None)
    ap.add_argument("--commit", default="")
    ap.add_argument("--note", default="")
    ap.add_argument("--progress", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if a.progress:
        print(progress())
        return
    ex = Path(a.excerpt).read_text(encoding="utf-8") if a.excerpt else ""
    print(card(a.stage, ex, a.commit, a.note))


if __name__ == "__main__":
    main()
