from collections import Counter
import csv
import io
import math
import platform
import random
import re

from kiwipiepy import Kiwi
import matplotlib.pyplot as plt
import requests
import streamlit as st
from transformers import pipeline

PAGE_TITLE = "웹툰/소설 원작 영상화 작품 공개 전후 반응 분석"
st.set_page_config(page_title=PAGE_TITLE, layout="wide")

SENTIMENT_MODEL_NAME = "matthewburke/korean_sentiment"

# 각색·연출·캐릭터 영역별 키워드 사전
ADAPTATION_KEYWORDS = {
    "각색·서사": {
        "각색", "원작", "설정", "전개", "스토리", "서사", "결말", "엔딩",
        "분량", "개연성", "대본", "빌드업", "원작초월", "원작훼손", "회차", "복선",
    },
    "연출·미장센": {
        "연출", "촬영", "영상미", "미장센", "조명", "색감", "액션", "CG",
        "특수효과", "음악", "OST", "편집", "속도감", "분위기", "퀄리티", "장면",
    },
    "캐릭터·연기": {
        "캐릭터", "싱크로율", "연기", "연기력", "배우", "캐스팅", "몰입",
        "케미", "대사", "표현", "캐붕", "주인공", "연기파",
    },
}

# 유튜버·요약·채널 향발 댓글 필터링 키워드
CREATOR_COMMENT_KEYWORDS = {
    "요약", "정리", "리캡", "편집", "목소리", "톤", "발음", "구독", "좋아요",
    "알림", "유튜버", "채널", "업로드", "고생", "수고", "감사", "고마워", "고맙",
}

# 분석에서 제외할 일반 명사 불용어
STOPWORDS = {
    "드라마", "영화", "웹툰", "소설", "원작", "작품", "진짜", "정말", "너무",
    "그냥", "완전", "보고", "사람", "생각", "느낌", "부분", "정도", "이번", "때문",
    "영상", "리뷰", "후기", "예고편", "티저", "유튜브",
}

def set_korean_font():
    """matplotlib 한글 폰트를 설정합니다."""
    plt.style.use("default")
    os_name = platform.system()
    if os_name == "Windows":
        plt.rc("font", family="Malgun Gothic")
    elif os_name == "Darwin":
        plt.rc("font", family="AppleGothic")
    else:
        plt.rc("font", family="NanumGothic")
    plt.rcParams["axes.unicode_minus"] = False

@st.cache_resource
def load_kiwi():
    """Kiwi 형태소 분석기를 캐싱합니다."""
    return Kiwi()

@st.cache_resource
def load_sentiment_model():
    """Hugging Face 한국어 문맥 기반 감성 분석 모델을 로드하고 캐싱합니다."""
    return pipeline(
        "sentiment-analysis",
        model=SENTIMENT_MODEL_NAME,
        tokenizer=SENTIMENT_MODEL_NAME,
        truncation=True,
        max_length=512,
    )

def filter_drama_comments(texts, exclude_creator):
    """유튜버 요약·편집·채널 향발 댓글을 제외하고 실제 감상 댓글을 반환합니다."""
    if not exclude_creator:
        return texts, 0
    kept = [t for t in texts if not any(w in t for w in CREATOR_COMMENT_KEYWORDS)]
    return kept, len(texts) - len(kept)

def search_videos(api_key, query, max_videos):
    """YouTube Data API로 키워드 검색 후 영상 상세 정보 딕셔너리 목록을 반환합니다."""
    url = "https://www.googleapis.com/youtube/v3/search"
    params = {
        "part": "snippet",
        "q": query.strip(),
        "type": "video",
        "maxResults": max_videos,
        "key": api_key.strip(),
        "relevanceLanguage": "ko",
    }
    res = requests.get(url, params=params, timeout=8)
    res.raise_for_status()
    videos = []
    for item in res.json().get("items", []):
        vid = item.get("id", {}).get("videoId")
        if vid:
            snippet = item.get("snippet", {})
            videos.append({
                "video_id": vid,
                "title": snippet.get("title", ""),
                "channel": snippet.get("channelTitle", ""),
                "url": f"https://www.youtube.com/watch?v={vid}",
            })
    return videos

def fetch_comments(api_key, video_id, max_results=20):
    """특정 유튜브 영상의 댓글 목록을 수집합니다."""
    url = "https://www.googleapis.com/youtube/v3/commentThreads"
    params = {
        "part": "snippet",
        "videoId": video_id,
        "key": api_key.strip(),
        "maxResults": max_results,
        "textFormat": "plainText",
        "order": "relevance",
    }
    try:
        res = requests.get(url, params=params, timeout=8)
        res.raise_for_status()
    except requests.HTTPError:
        return []

    comments = []
    for item in res.json().get("items", []):
        text = re.sub(r"\s+", " ", item["snippet"]["topLevelComment"]["snippet"]["textDisplay"]).strip()
        if text:
            comments.append(text)
    return comments

def collect_stage_comments(api_key, query, max_videos):
    """키워드 검색을 통해 공개 전/후 단계별 댓글과 수집된 영상 메타데이터 목록을 반환합니다."""
    found_videos = search_videos(api_key, query, max_videos)
    comments = []
    for video in found_videos:
        vid_comments = fetch_comments(api_key, video["video_id"], max_results=20)
        video["collected_count"] = len(vid_comments)
        comments.extend(vid_comments)
    return comments, found_videos

def summarize_sentiments(texts):
    """한국어 딥러닝 감성 분석 모델로 문장 전체 뉘앙스를 추론해 긍정/부정 및 100점 환산 점수를 반환합니다."""
    if not texts:
        return {
            "avg_score": 0.0,
            "pos_count": 0,
            "neg_count": 0,
            "pos_ratio": 0.0,
            "neg_ratio": 0.0,
        }

    clf = load_sentiment_model()
    predictions = clf(texts, batch_size=16)

    judgments = []
    scores_100 = []

    for pred in predictions:
        raw_label = str(pred["label"]).upper()
        prob = float(pred["score"])

        # matthewburke/korean_sentiment 라벨 규칙: LABEL_1 = 긍정, LABEL_0 = 부정
        is_positive = raw_label in {"LABEL_1", "1", "POSITIVE", "POS"}
        pos_prob = prob if is_positive else (1.0 - prob)

        score_100 = round(pos_prob * 100.0, 1)
        judgment = "긍정" if pos_prob >= 0.5 else "부정"

        judgments.append(judgment)
        scores_100.append(score_100)

    pos_count = sum(1 for j in judgments if j == "긍정")
    neg_count = sum(1 for j in judgments if j == "부정")
    total = len(texts)
    avg_score = round(sum(scores_100) / total, 1)
    pos_ratio = round((pos_count / total) * 100.0, 1)
    neg_ratio = round((neg_count / total) * 100.0, 1)

    return {
        "avg_score": avg_score,
        "pos_count": pos_count,
        "neg_count": neg_count,
        "pos_ratio": pos_ratio,
        "neg_ratio": neg_ratio,
    }

def extract_keywords(texts, focus_adaptation, distinct_from=None):
    """형태소 분석으로 명사 키워드를 추출하고, 필요 시 공개 전 대비 차별화 키워드를 강조합니다."""
    kiwi = load_kiwi()
    target_words = {w for words in ADAPTATION_KEYWORDS.values() for w in words}
    words = []

    for text in texts:
        cleaned = re.sub(r"[^가-힣A-Za-z\s]", " ", text)
        for token in kiwi.tokenize(cleaned):
            if token.tag in {"NNG", "NNP"} and len(token.form) >= 2 and token.form not in STOPWORDS:
                if not focus_adaptation or token.form in target_words:
                    words.append(token.form)

    counts = Counter(words)
    if distinct_from:
        pre_counts = Counter()
        for text in distinct_from:
            cleaned = re.sub(r"[^가-힣A-Za-z\s]", " ", text)
            for token in kiwi.tokenize(cleaned):
                if token.tag in {"NNG", "NNP"} and len(token.form) >= 2 and token.form not in STOPWORDS:
                    pre_counts[token.form] += 1

        boosted = Counter()
        for w, c in counts.items():
            weight = 1.9 if pre_counts[w] == 0 else (1.35 if pre_counts[w] < c else 0.65)
            boosted[w] = max(1, int(round(c * weight)))
        return boosted

    return counts

def plot_comparison(pre_sum, post_sum, title):
    """공개 전후 평균 감성 점수와 긍정 비율 비교 그래프를 생성합니다."""
    set_korean_font()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), facecolor="white")

    bars1 = axes[0].bar(
        ["공개 전", "공개 후"],
        [pre_sum["avg_score"], post_sum["avg_score"]],
        color=["#4F7CAC", "#2EC4B6"],
        width=0.42,
        edgecolor="none",
    )
    axes[0].set_ylim(0, 108)
    axes[0].axhline(50, color="#94A3B8", linestyle="--", linewidth=1)
    axes[0].set_title("평균 긍정 지수 (AI 문맥 추론 100점 환산)", fontsize=11.5, fontweight="bold", pad=10)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    for b in bars1:
        axes[0].text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 2.2,
            f"{b.get_height():.1f}점",
            ha="center",
            fontweight="bold",
            color="#1E293B",
        )

    bars2 = axes[1].bar(
        ["공개 전", "공개 후"],
        [pre_sum["pos_ratio"], post_sum["pos_ratio"]],
        color=["#6C63FF", "#FF9F1C"],
        width=0.42,
        edgecolor="none",
    )
    axes[1].set_ylim(0, 108)
    axes[1].set_title("긍정 댓글 비율 (%)", fontsize=11.5, fontweight="bold", pad=10)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    for b in bars2:
        axes[1].text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 2.2,
            f"{b.get_height():.1f}%",
            ha="center",
            fontweight="bold",
            color="#1E293B",
        )

    fig.suptitle(f"[{title}] 공개 전후 반응 비교", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    return fig

def plot_pie(summary_dict, title):
    """긍정·부정 비율 원그래프(파이차트)를 생성합니다."""
    set_korean_font()
    pos_c = summary_dict.get("pos_count", 0)
    neg_c = summary_dict.get("neg_count", 0)

    labels = []
    sizes = []
    colors = []
    if pos_c > 0:
        labels.append(f"긍정 ({pos_c}건)")
        sizes.append(pos_c)
        colors.append("#2EC4B6")
    if neg_c > 0:
        labels.append(f"부정 ({neg_c}건)")
        sizes.append(neg_c)
        colors.append("#FF6B6B")

    fig, ax = plt.subplots(figsize=(5.2, 4.2), facecolor="white")
    if not sizes:
        ax.text(0.5, 0.5, "데이터 없음", ha="center", va="center", fontsize=11)
    else:
        _, _, autotexts = ax.pie(
            sizes,
            labels=labels,
            autopct="%1.1f%%",
            colors=colors,
            startangle=90,
            counterclock=False,
            wedgeprops={"linewidth": 2, "edgecolor": "white"},
            textprops={"fontsize": 10.5, "color": "#1E293B"},
        )
        for at in autotexts:
            at.set_fontweight("bold")
            at.set_color("#0F172A")

    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
    plt.tight_layout()
    return fig

def plot_wordcloud(counts, title):
    """글자 크기 대비가 뚜렷하고 단어들이 오밀조밀하게 뭉치는 워드클라우드를 생성합니다."""
    set_korean_font()
    top_items = counts.most_common(42)

    fig, ax = plt.subplots(figsize=(11.5, 5.8), dpi=100, facecolor="#F8FAFC")
    ax.set_facecolor("#F8FAFC")
    ax.set_xlim(0, 1150)
    ax.set_ylim(0, 580)
    ax.axis("off")
    ax.set_title(title, fontsize=13.5, fontweight="bold", pad=12, color="#0F172A")

    if not top_items:
        ax.text(575, 290, "표시할 키워드가 없습니다.", ha="center", va="center", fontsize=13, color="#64748B")
        plt.tight_layout()
        return fig

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax_bbox = ax.get_window_extent(renderer=renderer)

    max_freq = max(c for _, c in top_items)
    min_freq = min(c for _, c in top_items)
    colors = [
        "#1D4ED8", "#0D9488", "#D97706", "#E11D48",
        "#4F46E5", "#16A34A", "#7C3AED", "#0284C7",
    ]

    rng = random.Random(7)
    placed_pixel_boxes = []

    for idx, (word, freq) in enumerate(top_items):
        if max_freq == min_freq:
            raw_norm = max(0.0, 1.0 - idx / max(1, len(top_items) - 1))
        else:
            raw_norm = (freq - min_freq) / (max_freq - min_freq)

        # 지수를 1.35로 높여 최상위 1~3위 단어는 압도적으로 크고, 하위 단어는 작게 대비 강조
        norm = raw_norm ** 1.35
        base_fontsize = int(round(12 + norm * 52))  # 최소 12pt ~ 최대 64pt
        color = colors[idx % len(colors)]

        for scale in (1.0, 0.85, 0.72):
            fontsize = max(11, int(round(base_fontsize * scale)))
            txt_obj = ax.text(
                575.0,
                290.0,
                word,
                fontsize=fontsize,
                fontweight="bold" if norm >= 0.2 else "semibold",
                color=color,
                alpha=0.96 if norm >= 0.3 else 0.85,
                ha="center",
                va="center",
                zorder=10 + int(norm * 30),
            )

            placed = False
            # 720회 세밀한 아르키메데스 나선 탐색으로 빈틈없이 밀착 배치
            for attempt in range(720):
                t = attempt / 720.0
                radius = (t ** 0.92) * 420.0
                angle = attempt * 1.6180339 + rng.uniform(-0.08, 0.08)
                cx = 575.0 + math.cos(angle) * radius * 1.28
                cy = 290.0 + math.sin(angle) * radius * 0.65

                txt_obj.set_position((cx, cy))
                bbox = txt_obj.get_window_extent(renderer=renderer)

                # matplotlib 기본 라인 여백을 상하로 살짝 안쪽으로 보정해 촘촘한 밀도 구현
                trim_x = 1.5
                trim_y = bbox.height * 0.14
                x0 = bbox.x0 + trim_x
                y0 = bbox.y0 + trim_y
                x1 = bbox.x1 - trim_x
                y1 = bbox.y1 - trim_y

                if (
                    x0 < ax_bbox.x0 + 10
                    or x1 > ax_bbox.x1 - 10
                    or y0 < ax_bbox.y0 + 10
                    or y1 > ax_bbox.y1 - 10
                ):
                    continue

                overlaps = any(
                    not (x1 <= px0 or x0 >= px1 or y1 <= py0 or y0 >= py1)
                    for (px0, py0, px1, py1) in placed_pixel_boxes
                )
                if not overlaps:
                    placed_pixel_boxes.append((x0, y0, x1, y1))
                    placed = True
                    break

            if placed:
                break
            txt_obj.remove()

    plt.tight_layout()
    return fig

def build_summary_csv(result, pre_kw, post_kw):
    """공개 전후 요약 수치와 상위 키워드 빈도표를 UTF-8 BOM CSV로 변환합니다."""
    buf = io.StringIO()
    writer = csv.writer(buf)

    pre_sum = result["pre_sum"]
    post_sum = result["post_sum"]

    writer.writerow(["[1] 공개 전후 감성 요약 비교 (AI 문맥 분석 기반)"])
    writer.writerow(["구분", "분석 댓글 수", "제외된 유튜버 댓글 수", "평균 긍정 지수(100점)", "긍정 댓글 수", "부정 댓글 수", "긍정 비율(%)", "부정 비율(%)"])
    writer.writerow([
        "공개 전",
        len(result["pre_texts"]),
        result["pre_removed"],
        pre_sum["avg_score"],
        pre_sum["pos_count"],
        pre_sum["neg_count"],
        pre_sum["pos_ratio"],
        pre_sum["neg_ratio"],
    ])
    writer.writerow([
        "공개 후",
        len(result["post_texts"]),
        result["post_removed"],
        post_sum["avg_score"],
        post_sum["pos_count"],
        post_sum["neg_count"],
        post_sum["pos_ratio"],
        post_sum["neg_ratio"],
    ])
    writer.writerow([])

    writer.writerow(["[2] 상위 핵심 키워드 빈도표 (Top 20)"])
    writer.writerow(["순위", "공개 전 키워드", "공개 전 가중빈도", "공개 후 키워드", "공개 후 가중빈도"])
    pre_top = pre_kw.most_common(20)
    post_top = post_kw.most_common(20)
    max_len = max(len(pre_top), len(post_top))
    for i in range(max_len):
        w_pre, c_pre = pre_top[i] if i < len(pre_top) else ("", "")
        w_post, c_post = post_top[i] if i < len(post_top) else ("", "")
        writer.writerow([i + 1, w_pre, c_pre, w_post, c_post])

    return buf.getvalue().encode("utf-8-sig")

def build_comments_csv(pre_texts, post_texts):
    """분석에 사용된 공개 전후 댓글 원문 목록을 UTF-8 BOM CSV로 변환합니다."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["시기", "번호", "댓글 내용"])
    for idx, t in enumerate(pre_texts, 1):
        writer.writerow(["공개 전", idx, t])
    for idx, t in enumerate(post_texts, 1):
        writer.writerow(["공개 후", idx, t])
    return buf.getvalue().encode("utf-8-sig")

def build_text_report(result, pre_kw, post_kw):
    """보고서 작성에 바로 활용할 수 있는 텍스트 요약 리포트를 생성합니다."""
    title = result["title"]
    pre_sum = result["pre_sum"]
    post_sum = result["post_sum"]
    diff_score = round(post_sum["avg_score"] - pre_sum["avg_score"], 1)
    diff_ratio = round(post_sum["pos_ratio"] - pre_sum["pos_ratio"], 1)

    lines = [
        "==================================================",
        f"[{title}] 공개 전후 반응 분석 요약 리포트 (AI 문맥 추론)",
        "==================================================",
        "",
        "1. 수집 데이터 현황",
        f"- 공개 전 분석 댓글: {len(result['pre_texts'])}건 (유튜버 반응 {result['pre_removed']}건 제외)",
        f"- 공개 후 분석 댓글: {len(result['post_texts'])}건 (유튜버 반응 {result['post_removed']}건 제외)",
        "",
        "2. 공개 전후 감성 지수 및 긍정 비율 변화",
        f"- 평균 긍정 지수: 공개 전 {pre_sum['avg_score']:.1f}점 -> 공개 후 {post_sum['avg_score']:.1f}점 ({diff_score:+.1f}점)",
        f"- 긍정 댓글 비율: 공개 전 {pre_sum['pos_ratio']:.1f}% ({pre_sum['pos_count']}건) -> 공개 후 {post_sum['pos_ratio']:.1f}% ({post_sum['pos_count']}건) ({diff_ratio:+.1f}%p)",
        "",
        "3. 주요 키워드 TOP 10",
        f"- 공개 전: {', '.join(f'{w}({c})' for w, c in pre_kw.most_common(10)) or '없음'}",
        f"- 공개 후: {', '.join(f'{w}({c})' for w, c in post_kw.most_common(10)) or '없음'}",
        "",
        "4. 수집 대상 유튜브 영상 목록",
        f"[공개 전 검색: {result.get('pre_query', '')}]",
    ]
    for idx, v in enumerate(result.get("pre_videos", []), 1):
        lines.append(f"  {idx}. {v['title']} | 채널: {v['channel']} | 수집 댓글: {v.get('collected_count', 0)}건 | {v['url']}")

    lines.append(f"[공개 후 검색: {result.get('post_query', '')}]")
    for idx, v in enumerate(result.get("post_videos", []), 1):
        lines.append(f"  {idx}. {v['title']} | 채널: {v['channel']} | 수집 댓글: {v.get('collected_count', 0)}건 | {v['url']}")

    return "\n".join(lines).encode("utf-8")

def render_result(result):
    """공개 전후 비교, 핵심 키워드 워드클라우드, 분석 댓글 목록 세 탭을 출력합니다."""
    clean_title = result["title"]
    pre_sum = result["pre_sum"]
    post_sum = result["post_sum"]
    pre_texts = result["pre_texts"]
    post_texts = result["post_texts"]

    st.success(
        f"수집 및 AI 문맥 분석 완료 — 공개 전 {len(pre_texts)}건(유튜버 반응 {result['pre_removed']}건 제외) / "
        f"공개 후 {len(post_texts)}건(유튜버 반응 {result['post_removed']}건 제외)"
    )

    with st.expander("수집 대상 유튜브 영상 목록 보기 (출처 및 링크)"):
        v_col1, v_col2 = st.columns(2)
        with v_col1:
            st.markdown(f"공개 전 수집 영상 (`{result.get('pre_query', '')}`)")
            for idx, v in enumerate(result.get("pre_videos", []), 1):
                st.markdown(
                    f"{idx}. [{v['title']}]({v['url']})  \n"
                    f"   - 채널: `{v['channel']}` · 수집 댓글: `{v.get('collected_count', 0)}건`"
                )
        with v_col2:
            st.markdown(f"공개 후 수집 영상 (`{result.get('post_query', '')}`)")
            for idx, v in enumerate(result.get("post_videos", []), 1):
                st.markdown(
                    f"{idx}. [{v['title']}]({v['url']})  \n"
                    f"   - 채널: `{v['channel']}` · 수집 댓글: `{v.get('collected_count', 0)}건`"
                )

    pre_kw = extract_keywords(pre_texts, focus_adaptation=result["focus_adaptation"])
    post_kw = extract_keywords(
        post_texts,
        focus_adaptation=result["focus_adaptation"],
        distinct_from=pre_texts if result["distinct_mode"] else None,
    )

    dl1, dl2, _ = st.columns([1.3, 1.3, 2.4])
    with dl1:
        st.download_button(
            label="요약 수치·키워드 CSV 다운로드",
            data=build_summary_csv(result, pre_kw, post_kw),
            file_name=f"{clean_title}_반응분석_요약.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            label="분석 요약 리포트(TXT) 다운로드",
            data=build_text_report(result, pre_kw, post_kw),
            file_name=f"{clean_title}_반응분석_리포트.txt",
            mime="text/plain",
            use_container_width=True,
        )

    tab1, tab2, tab3 = st.tabs(["공개 전후 비교", "핵심 키워드 워드클라우드", "분석 댓글 목록"])

    with tab1:
        diff = round(post_sum["avg_score"] - pre_sum["avg_score"], 1)
        c1, c2, c3 = st.columns(3)
        c1.metric("공개 전 평균 긍정 지수", f"{pre_sum['avg_score']:.1f}점")
        c2.metric("공개 후 평균 긍정 지수", f"{post_sum['avg_score']:.1f}점", delta=f"{diff:+.1f}점")
        c3.metric("공개 후 긍정 비율", f"{post_sum['pos_ratio']:.1f}%", delta=f"{post_sum['pos_ratio'] - pre_sum['pos_ratio']:+.1f}%p")

        st.pyplot(plot_comparison(pre_sum, post_sum, clean_title))

        p1, p2 = st.columns(2)
        with p1:
            st.pyplot(plot_pie(pre_sum, "공개 전 긍정·부정 비율"))
        with p2:
            st.pyplot(plot_pie(post_sum, "공개 후 긍정·부정 비율"))

    with tab2:
        st.pyplot(plot_wordcloud(post_kw, f"[{clean_title}] 공개 후 핵심 키워드 워드클라우드"))

    with tab3:
        s_col, d_col = st.columns([3, 1.2])
        with s_col:
            search_word = st.text_input("댓글 내 단어 검색", placeholder="찾고 싶은 단어를 입력하세요 (예: 원작, 배우, 엔딩)")
        with d_col:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            st.download_button(
                label="댓글 목록 CSV 다운로드",
                data=build_comments_csv(pre_texts, post_texts),
                file_name=f"{clean_title}_분석댓글_목록.csv",
                mime="text/csv",
                use_container_width=True,
            )

        q = search_word.strip()
        filtered_pre = [t for t in pre_texts if not q or q in t]
        filtered_post = [t for t in post_texts if not q or q in t]

        col_pre, col_post = st.columns(2)
        with col_pre:
            st.subheader(f"공개 전 분석 댓글 ({len(filtered_pre)}건)")
            if not filtered_pre:
                st.info("표시할 공개 전 댓글이 없습니다.")
            else:
                st.dataframe(
                    [{"번호": i, "댓글 내용": t} for i, t in enumerate(filtered_pre, 1)],
                    use_container_width=True,
                    hide_index=True,
                )

        with col_post:
            st.subheader(f"공개 후 분석 댓글 ({len(filtered_post)}건)")
            if not filtered_post:
                st.info("표시할 공개 후 댓글이 없습니다.")
            else:
                st.dataframe(
                    [{"번호": i, "댓글 내용": t} for i, t in enumerate(filtered_post, 1)],
                    use_container_width=True,
                    hide_index=True,
                )

def main():
    set_korean_font()
    st.title(PAGE_TITLE)

    with st.sidebar:
        st.header("작품 및 API 설정")
        title = st.text_input("작품명", value="", placeholder="예: 내 남편과 결혼해줘")
        yt_api_key = st.text_input("YouTube API Key", type="password")

        clean_title_preview = title.strip()
        default_pre = f"{clean_title_preview} 티저 예고편" if clean_title_preview else ""
        default_post = f"{clean_title_preview} 리뷰 후기" if clean_title_preview else ""

        st.header("키워드 검색 설정")
        pre_query = st.text_input("공개 전 검색 키워드", value=default_pre, placeholder="예: 작품명 티저 예고편")
        post_query = st.text_input("공개 후 검색 키워드", value=default_post, placeholder="예: 작품명 리뷰 후기")
        max_videos = st.slider("시기별 검색 영상 수", 1, 3, 2)

        st.header("필터 및 키워드 옵션")
        exclude_creator = st.checkbox("유튜버 요약·편집·채널 반응 댓글 제외", value=True)
        focus_adaptation = st.checkbox("각색·연출·캐릭터 키워드만 보기", value=False)
        distinct_mode = st.checkbox("공개 전과 구별되는 공개 후 키워드 강조", value=True)
        run_clicked = st.button("키워드 검색 및 분석 실행", type="primary", use_container_width=True)

    if run_clicked:
        clean_title = title.strip()
        if not clean_title:
            st.error("작품명을 입력해 주세요.")
            return
        if not yt_api_key.strip():
            st.error("YouTube API Key를 입력해 주세요.")
            return

        final_pre_query = pre_query.strip() or f"{clean_title} 티저 예고편"
        final_post_query = post_query.strip() or f"{clean_title} 리뷰 후기"
        status_box = st.empty()

        try:
            status_box.info("1/2단계: 키워드로 유튜브 영상 검색 및 댓글 수집 중...")
            raw_pre, pre_videos = collect_stage_comments(yt_api_key, final_pre_query, max_videos)
            raw_post, post_videos = collect_stage_comments(yt_api_key, final_post_query, max_videos)

            pre_texts, pre_removed = filter_drama_comments(raw_pre, exclude_creator)
            post_texts, post_removed = filter_drama_comments(raw_post, exclude_creator)

            if not pre_texts or not post_texts:
                status_box.empty()
                st.warning("분석할 감상 댓글이 부족합니다. 작품명이나 검색 키워드를 바꿔보세요.")
                return

            status_box.info("2/2단계: 한국어 AI 딥러닝 모델로 댓글 전체 뉘앙스 분석 중... (최초 실행 시 모델 다운로드로 10~20초 소요)")
            _ = load_kiwi()
            pre_sum = summarize_sentiments(pre_texts)
            post_sum = summarize_sentiments(post_texts)
            status_box.empty()

            st.session_state["analysis_result"] = {
                "title": clean_title,
                "pre_query": final_pre_query,
                "post_query": final_post_query,
                "pre_videos": pre_videos,
                "post_videos": post_videos,
                "pre_texts": pre_texts,
                "post_texts": post_texts,
                "pre_removed": pre_removed,
                "post_removed": post_removed,
                "pre_sum": pre_sum,
                "post_sum": post_sum,
                "focus_adaptation": focus_adaptation,
                "distinct_mode": distinct_mode,
            }
        except Exception as e:
            status_box.empty()
            st.error(f"실행 중 오류가 발생했습니다: {e}")
            return

    if "analysis_result" in st.session_state:
        res = dict(st.session_state["analysis_result"])
        res["focus_adaptation"] = focus_adaptation
        res["distinct_mode"] = distinct_mode
        render_result(res)
    else:
        st.info("왼쪽에 작품명과 YouTube API Key를 입력한 뒤 [키워드 검색 및 분석 실행]을 눌러주세요.")

if __name__ == "__main__":
    main()