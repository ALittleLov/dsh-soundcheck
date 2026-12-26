"""Opt-in topic routing for music questions. No inference about a recording.

The strict search remains a separate, unchanged comparison. A route requires
a visible label, a recognized strict shorthand or co-occurring cues. Never
promote BM25 neighbours or an empty route to a knowledge-coverage verdict.
"""
from __future__ import annotations

import re
from .core import MusicCore, _norm

# Each rule requires *all* its cue groups within one bounded passage. These
# are retrieval cues for reading existing entries, not criteria for proving
# the relationship. Keep the evidence for each match in normalized offsets.
_ROLE = (r"声部|声轨|乐器|旋律线|主旋律|伴奏|乐队|人声|歌声|嗓音|主唱|"
         r"伴唱|和声部|合唱|独唱|男声|女声|男高音|女高音|弦乐|铜管|木管|"
         r"贝[司斯]|吉他|键盘|钢琴|电子琴|提琴|小号|长号|长笛|短笛|萨克斯|合成器|"
         r"二胡|笛子|琵琶|古筝|唢呐|笙|大管|簧管|竖琴|圆号|镲|"
         r"打击乐|架子鼓|鼓组|鼓点|底鼓|军鼓|(?<![敲打击])鼓(?!励|掌|舞|手)")
_ACTIVITY = (r"入唱|开唱|开口唱|开声|出声|起唱|开奏|起奏|进来|进场|进入|进歌|"
             r"进唱|再进|先[进响]|后进|加入(?!混响|压缩|延迟|失真|效果|插件)|接入|交接|入场|响起|开始[唱响奏]|"
             r"先后|先开始|进出|接上|几秒.{0,4}(?:听到|听见|才有)|出现|起点|起始|"
             r"停[下顿唱奏]|休止|断掉|中断|暂歇|空[白档]|留空|退出|退场|消失|"
             r"静[音默]|无声|没[有再]?[唱响]|[还仍]在[响唱奏打弹拉演]|"
             r"重[叠合]|交叠|叠进|铺底|层数|层次|几层|活动|达标|过线|"
             r"(?:低于|高于|超过|越过|掉到|跌到|跌破).{0,4}(?:阈值|门槛)|淡[入出]")
_PITCH = r"音高|基频|音符|两个音|两音|频率|[a-g][#b♯♭]?[0-9]|(?<![a-z])f0|赫兹|hz"
_DISTANCE = (r"相差|差[几多少距异]|高[了出低几多]|低[了几多]|上[下行升移跳]|"
             r"下[行降移跳]|升[高了]|降[低了]|往[上下]|跳[了进]|移动|走向|距离|比值|频率比")
_UNIT = r"半音|全音|\d\s*音分|几[个度]?音分|[大小纯增减高低][二三四五六七八]度|八度|同度"
_RULES = (
    ("concept:texture", "layer_activity", _ROLE, _ACTIVITY),
    ("concept:texture", "vocal_timing", r"入唱|开唱|起唱|开始唱|开口唱|停唱", r"几秒|何时|时间|位置|什么时候|在哪|哪[一格个拍段里]|先后"),
    ("concept:texture", "layer_overlap", _ROLE, r"一起[进停响唱奏]|同时[进停响唱奏]|齐进|齐停|同响|同进|同停|同[时刻].{0,4}发声"),
    ("concept:texture", "layer_count", r"声部|音轨|人声轨|乐器|伴奏|旋律线", r"几[个条件种]|多少|层数|同时|一起"),
    ("concept:doubling", "line_reinforcement", _ROLE + r"|旋律|配器|歌手", r"加倍(?!努力)|齐[奏唱]|叠[奏唱]|同[一条样]旋律|同一条旋律|复制.{0,5}八度"),
    ("concept:interval", "pitch_distance", _PITCH, _DISTANCE),
    ("concept:interval", "pitch_pair", r"音高|基频|(?<![a-z])f0", r"\d\s*(?:hz|赫兹).{0,16}\d\s*(?:hz|赫兹)"),
    ("concept:interval", "interval_units", _UNIT, _PITCH + "|" + _DISTANCE + r"|移调|相隔|移[高低]|高[几多]|低[几多]"),
    ("concept:interval", "line_pitch_change", _ROLE + r"|旋律", r"升了|降了|往[上下]走|跳[进了]|[高低]了?几[个度]|差.{0,4}半音"),
    ("concept:contrapuntal-motion", "relative_motion", r"声部|两条线|旋律线|两部", r"背向|反向|相向|平行|同向|一升一降|一上一下|保持不动"),
    ("concept:homorhythm", "rhythm_alignment", _ROLE, r"(?:起音|收音|节奏|时值).{0,5}(?:一致|相同|对齐|同步)|一起换音|同时换音"),
)

# Common technical or everyday senses of short Chinese terms.
_GUARDS = {
    "采样": r"采样(?!率|频率|点|定理|精度|位深|数据|间隔|周期|器)",
    "节奏": r"节奏(?!组|部)",
    "同节奏": r"(?<!不)同节奏",
    "动机": r"动机(?!器)",
    "切分": r"切分(?!文件|数据|音频|片段|窗口|帧|字符)",
}
_AMBIGUOUS = {"动机", "终止", "呼应", "桥段", "切分", "即兴"}
_MUSIC = re.compile(_ROLE + r"|音[乐程型符阶高]|旋律|和弦|和声|谱面|曲[调式子]|节拍|节奏|小节|乐句|乐段|强拍|弱拍|重音")
_NON_LINE = re.compile(r"(?:音量|速度|力度|时长|电平|响度|增益|振幅|频率|拍速|节奏|音轨数|人数|报酬|费用).{0,3}加倍|加倍.{0,3}(?:音量|增益|音轨数|速度|报酬|费用)")
_NON_PITCH = re.compile(r"音量|速度|力度|时长|电平|响度|增益|振幅|拍速|采样率|分贝|db(?:fs)?")
_CHECK_SCOPE = {
    "performer_identity_or_count": r"几[名位个](?:不同的?)?(?:歌手|人|演唱者)|多少(?:位|名)?歌手|不同歌手|歌手身份|某位歌手|谁[来在唱]|同一(?:位|个)?(?:歌手|人)|人数|署名",
    "production_or_processing": r"推子|混响|压缩器?|均衡器|增益|衰减|限制器|去齿音|调音台|母带|自动化|插件|侧链",
    "estimation_method": r"倒谱|串音|泄漏|分离器|分离模型|置信度|误检|漏检",
}


def _hit(m: re.Match, offset: int = 0) -> dict:
    return {"text": m.group(), "span": [offset + m.start(), offset + m.end()]}


def _labels(text: str, visible: dict):
    # Longest overlapping label wins so 三和弦 won't also route 和弦.
    matches = []
    for rid, record in visible.items():
        for raw in [record["canonical_name"], *record.get("aliases", [])]:
            label = _norm(raw)
            if not label:
                continue
            if text == label:
                yield rid, "exact_label", [{"text": text, "span": [0, len(text)]}]
                continue
            if not re.search(r"[\u3400-\u9fff]", label):
                continue
            if label in _AMBIGUOUS and not _MUSIC.search(text):
                continue
            for m in re.finditer(_GUARDS.get(label, re.escape(label)), text):
                matches.append((-len(label), m.start(), rid, _hit(m)))
    occupied = set()
    for _, _, rid, hit in sorted(matches, key=lambda item: item[:3]):
        covered = range(*hit["span"])
        if occupied.isdisjoint(covered):
            occupied.update(covered)
            yield rid, "embedded_label", [hit]


def _cues(text: str, visible: dict):
    # Sentence boundaries and bounded distance prevent widely separated
    # mentions from satisfying one another. Decimal points are not separators.
    for sentence in re.finditer(r"[^。!?;\n]+", text):
        part = sentence.group()
        for rid, rule, *groups in _RULES:
            if rid not in visible:
                continue
            for first in re.finditer(groups[0], part):
                left = max(0, first.start() - 32)
                right = first.end() + 32
                window = part[left:right]
                if rid == "concept:doubling" and _NON_LINE.search(window):
                    continue
                if rule == "line_pitch_change" and _NON_PITCH.search(window):
                    continue
                hits = [_hit(first, sentence.start())]
                for group in groups[1:]:
                    other = re.search(group, window)
                    if not other:
                        break
                    hits.append(_hit(other, sentence.start() + left))
                else:
                    yield rid, rule, hits
                    break


def route_topics(core: MusicCore, question: str) -> dict:
    """Return up to five visible topic candidates plus strict top-five IDs.

    Spans are half-open Python character offsets in the normalized question.
    This optional Chinese router does not alter search_knowledge or its policy.
    """
    if not isinstance(question, str) or not question.strip() or len(question) > 4096:
        raise ValueError("question must be non-blank text up to 4096 characters")
    text = _norm(question)
    strict = core.search_knowledge(question, max_results=5, abstain_on_low_coverage=True)
    strict_ids = [item["record_id"] for item in strict["results"]]
    visible = {rid: rec for rid, rec in core.records.items() if core._visible(rec, False, False)}
    matches = [*_labels(text, visible), *_cues(text, visible)]
    exact = [m for m in matches if m[1] == "exact_label"]
    if exact:
        matches = exact
    if text == "加倍" and strict_ids[:1] == ["concept:doubling"]:
        matches.append((strict_ids[0], "strict_shorthand", [{"text": text, "span": [0, len(text)]}]))
    # Whole labels first, then first mention. Prefer a specific title/alias
    # over co-occurrence when their first matched positions are equal.
    def order(item):
        rid, kind, hits = item
        return (kind != "exact_label", min(h["span"][0] for h in hits),
                kind != "embedded_label", rid)

    routes = {}
    for rid, kind, hits in sorted(matches, key=order):
        if rid not in routes:
            routes[rid] = {"record_id": rid, "basis": kind, "anchors": hits,
                           "strict_rank": strict_ids.index(rid) + 1 if rid in strict_ids else None}
    ids = list(routes)[:5]
    scope = [{"aspect": key, **_hit(m)} for key, pattern in _CHECK_SCOPE.items()
             if (m := re.search(pattern, text))]
    return {
        "router": "zh-topic-cues-1",
        "normalized_question": text,
        "strict_ids": strict_ids,
        "knowledge_ids": ids,
        "routes": [routes[rid] for rid in ids],
        "truncated_count": len(routes) - len(ids),
        "topic_status": ("no_topic_anchor" if not ids else
                         "additional_topics" if set(ids) - set(strict_ids) else "strict_topics"),
        "question_coverage": "not_assessed",
        "scope_mentions_to_check": scope,
        "boundary": "Topic candidates only. Inspect record scope and data separately. A topic hit does not establish an answer or evidence. An empty route cannot distinguish a retrieval miss from absent knowledge.",
    }
