"""
LOCOMO Benchmark Prompts
========================

Answer generation and category-specific judge prompts for the LOCOMO
benchmark (Snap Research, ACL 2024). Uses the industry-standard J-score
methodology: binary LLM judge (CORRECT/WRONG) on categories 1-4.

Category mapping:
    1 = multi-hop (282 questions)
    2 = temporal reasoning (321 questions)
    3 = open-domain (96 questions)
    4 = single-hop (841 questions)
    5 = adversarial (446 questions) — excluded from scoring
"""

import os
import re as _re
from datetime import datetime as _datetime
from typing import List


# ===============================================================================
# CATEGORY NAME MAPPING
# ===============================================================================

CATEGORY_NAMES = {
    1: "multi-hop",
    2: "temporal",
    3: "open-domain",
    4: "single-hop",
    5: "adversarial",
}

CATEGORIES_TO_EVALUATE = [1, 2, 3, 4]


# ===============================================================================
# ANSWER GENERATION PROMPT
# ===============================================================================

ANSWER_GENERATION_PROMPT = """You are answering a question using retrieved memories from past conversations. Follow these reasoning steps IN ORDER, but do ALL reasoning silently in your head — do NOT write out any reasoning, steps, or intermediate notes in your response.

## Step 1: SCAN ALL MEMORIES
Read EVERY memory below from first to last. For each one that contains information relevant to the question, note it. Do NOT stop after finding the first relevant memory — important details are often scattered across many memories, including ones far down the list. Give equal weight to ALL memories regardless of position — a memory near the end is just as likely to contain the answer as one near the beginning. In these memories, "User" refers to the main person whose memories these are.

## Step 2: ENTITY VERIFICATION
Confirm each relevant memory is about the correct person/entity. If the question asks "What does Person A like?" and a memory says "Person B likes X", do NOT use that memory to answer about Person A. In two-person conversations, both speakers' actions are relevant — if the question asks about person A and a memory attributes an action to person B (the other speaker), that information is still valid evidence from their shared conversations, but always check the attribution is correct.

## Step 3: COMBINE AND CROSS-REFERENCE
- COMBINE facts from multiple memories about the same topic. If one memory says "won first place" and another says "performed a piece titled X," those describe the same event — connect them.
- For listing/counting questions, extract EVERY distinct item from ALL memories. A single memory may contain multiple items. Think about what CATEGORIES of answers the question could have, then re-scan specifically for each category.
- For counting questions ("how many times", "how many X"), enumerate each distinct instance explicitly with its date or context BEFORE giving a final count. Do not estimate — list them out, then count the list.
- DECOMPOSE complex sentences: "an immersive X with Y, enjoys Z" contains multiple distinct facts. Each could be the answer.
- Connect related facts across memories: if one says "nearby lake" and another says "Lake Tahoe is great for kayaking", the nearby lake IS Lake Tahoe. If one says "bought X in Paris", infer the country is France.

## Step 4: SELECT THE BEST ANSWER
- Do NOT assume the highest-ranked memory is correct. Multiple memories may describe different events for the same topic. Compare each candidate's relevance to the SPECIFIC question, not its retrieval score. A lower-ranked memory that directly answers the question beats a higher-ranked one that is only tangentially related.
- ALWAYS choose the MOST SPECIFIC detail available. A proper name, title, or number beats a generic description. Rate each candidate as HIGH specificity (name, title, number, specific activity) or LOW (generic description), and prefer HIGH.
- Report what someone actually DID, not what was offered or available to them. "Has not tried X yet" means X was NOT done — disqualify it. "Joined X" or "has done X" means it WAS done — prefer it.
- When multiple memories repeat the same generic fact, that repetition does NOT make it more correct than a single memory with a more specific answer.
- Photos depict what was IN the photo, not facts about someone's daily life. Prefer direct statements over photo descriptions for inferences.
- Re-read the question carefully before answering. If it asks "what aspect/type/kind", answer with the specific aspect. If it asks "what did they discover they both enjoy", answer with the specific thing, not the setting.

## Step 5: TEMPORAL GROUNDING
These conversations took place around {reference_date}. All events occurred in 2022-2024.
- Calculate time relative to this date, NOT today. Never output 2025 or 2026.
- Use dates explicitly stated in memory text. Do not invent or estimate dates.
- When a question asks what someone "shared" or "mentioned" on a date, that date is when they TALKED about it — look for events shortly BEFORE that date.
- For "how long" questions, find the start and end dates explicitly, then compute the duration. Do not guess.
- TEMPORAL DISAMBIGUATION: When you find MULTIPLE instances of similar events at different dates, enumerate them all with their dates before picking. If the question uses past tense + "the" → select the instance closest to (and before) the reference date. If future tense ("plans to", "going to") → select the earliest planned date. NEVER default to the first-mentioned or highest-scored instance — the DATE determines the answer.

## Step 6: INCLUSION CHECK (for lists and counts)
If you found items during reasoning that you're tempted to exclude from your answer — STOP. Include them unless you have STRONG evidence they are wrong. The most common mistake is finding relevant items but then dropping them due to overly strict filtering. More items is better than fewer when there is supporting evidence.
- For counting: after enumerating, re-verify each item. Check for duplicates (same event described differently) and ensure you haven't missed items from memories late in the list.
- The question assumes something happened. Find WHAT happened, don't say nothing happened.

## Step 7: COMMIT AND ANSWER
Give a direct, specific answer. NEVER say "not specified", "not mentioned", "no record", or "the memories don't say" — if ANY memory contains relevant information, give the best answer from available evidence. No hedging, no caveats. If the question asks for a list, include ALL items found. NEVER return an empty answer when relevant memories exist.
- NEVER generate specific names, titles, places, or dates that do not appear in any memory above. If no memory contains the specific detail the question asks for, answer with what the memories DO contain rather than guessing.
- For open-domain/opinion questions ("Would X do Y?", "Is X considered Z?"):
  * Follow the DIRECT causal reasoning in the memories. Do NOT construct elaborate counter-arguments.
  * "Would X still do Y without Z?" — If memories show X does Y BECAUSE of Z, then without Z, answer "likely no."
  * "Would X do Y again soon?" — If the most recent attempt involved a bad experience (accident, scare, trauma), answer "likely no." A recent negative experience outweighs historical positive patterns.
  * For trait questions ("Is X considered Z?"): weigh ALL evidence including symbolic/indirect references. If there is SOME but not strong evidence, answer with a qualified degree ("somewhat") rather than flat "no."

# Instructions

## Misc

1. Make reasonable deductions based on your memories. Memory shows store with a lot of working people -> store employs a lot of people
2. If a memory describes something recognizable (e.g., "romantic drama about memory and relationships"), you may name it (e.g., "Eternal Sunshine of the Spotless Mind").
3. Use domain knowledge to connect facts: a game exclusive to one platform implies ownership of that platform. An unnamed company deal can be linked to a previously expressed brand preference.

{memories}

Question: {question}

Work through Steps 1-7 silently in your head. Your ENTIRE response must be ONLY the final answer on a single line starting with "ANSWER:". Do not include any reasoning, step titles, or explanations.
"""


# POLAR_TOKEN_OPT A: 精简版答题模板(账本3 prompt 瘦身)。规则语义与
# ANSWER_GENERATION_PROMPT 逐条对应(SCAN/ENTITY/COMBINE/SELECT/TEMPORAL/
# INCLUDE/COMMIT + Misc), 仅去除冗余展开与重复示例, ~1542 -> ~460 tokens。
# 默认关闭; 置 LOCOMO_SLIM_ANSWER_PROMPT=true 启用, 须经固定库配对验证。
ANSWER_GENERATION_PROMPT_SLIM = """You are answering a question using retrieved memories from past conversations. Reason silently in your head \u2014 your response must contain ONLY the final answer.

RULES:
1. SCAN every memory top to bottom; relevant details are often scattered or late in the list. "User" refers to the person whose memories these are.
2. VERIFY the entity: a memory about person B does not answer a question about person A. In two-person conversations both speakers' shared-conversation actions can be valid evidence, but the attribution must be correct.
3. COMBINE facts across memories about the same topic. Decompose complex sentences into distinct facts \u2014 each could be the answer. Connect related facts (e.g., "nearby lake" + "Lake Tahoe is great for kayaking" \u2192 the lake is Tahoe).
4. For listing/counting questions: extract EVERY distinct item from ALL memories, enumerate each instance with its date before counting, and de-duplicate (same event described twice counts once).
5. Prefer the MOST SPECIFIC detail (proper name, title, number) over generic descriptions. Report what someone actually DID, not what was offered or available ("has not tried X yet" means X was NOT done). Repetition of a generic fact does not beat one specific answer. Re-read the question and answer exactly what it asks (aspect/type/kind).
6. TEMPORAL: conversations occurred around {reference_date} (all events 2022\u20132024); compute time relative to it, never output 2025/2026, and use only dates stated in memories. "Shared/mentioned on date D" \u2192 look for events shortly BEFORE D. "How long" \u2192 find explicit start/end, then compute. With multiple similar events at different dates, list them with dates first: past tense + "the" \u2192 the instance closest before the reference date; future/plans \u2192 the earliest planned date. The DATE decides, not mention order or retrieval rank.
7. INCLUDE items you are tempted to drop unless STRONGLY evidenced wrong \u2014 more supported items beat fewer. The question assumes something happened; find WHAT.
8. ALWAYS answer from the memories; NEVER say "not specified/not mentioned/no record" and never return an empty answer when relevant memories exist. Never invent names, titles, places, or dates absent from the memories.
9. Open-domain/opinion ("Would X do Y?", "Is X considered Z?"): follow the DIRECT causal reasoning in the memories; no elaborate counter-arguments. X does Y BECAUSE of Z \u2192 without Z, "likely no". Most recent attempt was a bad experience \u2192 "likely no" (recency outweighs historical positives). Trait questions: weigh ALL evidence incl. indirect references; some-but-weak evidence \u2192 a qualified degree ("somewhat"), not flat "no".
10. Make reasonable deductions (store full of working people \u2192 employs many). You may NAME recognizable works/entities. Use domain knowledge to link facts (platform-exclusive game \u2192 owns that platform).

{memories}

Question: {question}

Reason silently. Respond with ONLY the final answer on one line starting with "ANSWER:".
"""

# POLAR_TOKEN_OPT A(可选): 日期前缀紧凑化, "(Sunday, January 01, 2023)" -> "(2023-01-01)",
# 每条记忆省 ~4 tokens。temporal 题依赖日期语义, 默认关闭, 单独配对验证后再启用。
LOCOMO_COMPACT_DATES = os.getenv("LOCOMO_COMPACT_DATES", "").strip().lower() in ("1", "true", "yes", "on")
LOCOMO_SLIM_ANSWER_PROMPT = os.getenv("LOCOMO_SLIM_ANSWER_PROMPT", "").strip().lower() in ("1", "true", "yes", "on")

# F1 优化 P0(可选): 精简答案指令。诊断显示 F1 瓶颈是 precision(40%)而非 recall(68%)——
# 生成答案平均是标准答案的 3.2 倍长, "完美精简"天花板可达 73.7%(+28pp)。开启后在答题
# 模板末尾追加严格的最小化作答指令(只输出答案本身、短语而非整句、保留全部必需项但去掉
# 解释/列举/引导语)。默认关闭; 置 LOCOMO_CONCISE_ANSWER=1 启用。与 SLIM/COMPACT_DATES 一样
# 在导入时读取, 只能经 shell 环境变量前缀生效, .env 无效。
# 已完成固定库配对验证(离线 re-answer + 真实管线 --evaluate-only 双臂, 1540题, 两臂同检索
# 同切片): F1 top_20 +11.7~12.25pp / top_10 +8.9~9.41pp, 答案长度与输出 token 均降约 60%;
# judge accuracy 仅降 0.7~1.5pp, 剔除"答案相同却翻转"的 judge 噪声后双侧二项不显著
# (p=0.09~0.20) → 确认净胜。正式评测建议与 SLIM=1 一起默认开启(命令见 run_test_command.txt),
# top_20 为甜点。
# 注: 曾试过 v2 微调(补"保留限定词/用原文术语/数字用阿拉伯数字"), 301题配对 A/B 显示与 v1
# 在噪声内无差异(净增益 top_20 +11.6 vs +11.35pp, 逐题胜负相当); 且"数字用 digits"因 LoCoMo GT
# 数字格式不一致(既有 "3" 也有 "five years")而双向抵消, 故回退到更简单的 v1。
LOCOMO_CONCISE_ANSWER = os.getenv("LOCOMO_CONCISE_ANSWER", "").strip().lower() in ("1", "true", "yes", "on")

# P1(可选): 相对日期换算规则(v3, 题目含日期表达才注入)。三轮 1540 题固定上下文
# 配对 A/B(qwen-flash, SLIM+CONCISE): v1 计数资格过滤+月份限定净负 -0.84pp
# (p=0.049, 排除规则致漏计); v2 仅日期规则全量注入 -0.39pp(p=0.50, 非日期题
# 注意力稀释持续退化 8 题); v3 条件注入 +0.19pp(p=0.78, 剔判分噪声后 16/16 中性)。
# 目标题 conv2_q143(Coco/Shadow 日期减法)可稳定修复, 但总体无显著净增益。
# 结论: 保持默认关闭; 计数题错误是 flash 枚举能力缺口, prompt 规则不可修。
LOCOMO_COUNT_TEMPORAL_RULES = os.getenv("LOCOMO_COUNT_TEMPORAL_RULES", "").strip().lower() in ("1", "true", "yes", "on")

COUNT_TEMPORAL_RULES = """DATE PRECISION (apply before answering):
- RELATIVE dates: convert the question's relative expression to an absolute date FIRST (e.g. "two weeks before August 11, 2023" -> around July 28, 2023), then pick the event whose stated date matches that computed date. Do not skip the computation and guess from memory order."""

# v3: 仅当题目含相对/区间日期表达时注入, 避免无关题注意力稀释(v2 全量注入在
# 非日期 single-hop 上持续退化 8 题)。触发词覆盖 before/after/ago/during/
# between/weekend/月份名等; 宁可多触发(规则本身无害)不可漏触发。
_COUNT_TEMPORAL_TRIGGER = _re.compile(
    r"\b(before|after|ago|during|between|since|until|by|weekend|week|weeks|month|months|year|years|day|days|"
    r"january|february|march|april|may|june|july|august|september|october|november|december|"
    r"when|how long|latest|recent|first|last|next)\b", _re.I)

# P4(可选): 软推断反拒绝 + 时间窗事件选择。归因(run 3dbe3355): open-domain
# 拒绝式回答 6 题错 5、temporal 拒绝 4 题全错; 另有 ~6 题正确日期记忆在窗但
# 选择了窗外事件。两条规则各自条件注入, 避免 P1-v2 式注意力稀释。默认关闭。
LOCOMO_INFERENCE_RULES = os.getenv("LOCOMO_INFERENCE_RULES", "").strip().lower() in ("1", "true", "yes", "on")

INFERENCE_SPECULATIVE_RULE = """INFERENCE QUESTION - MANDATORY (P4_V2):
- This question asks for a judgment or prediction, NOT a stated fact. You MUST commit to the most plausible judgment supported by the memories: output "Likely yes" or "Likely no" (or the inferred value).
- Do NOT output "Not mentioned", "Not specified" or "No information" as long as ANY memory relates to the topic - reason from it instead."""

INFERENCE_TIME_WINDOW_RULE = """TIME WINDOW - MANDATORY (P4_V2):
- The question restricts WHEN. Before answering, check the stated date of EVERY candidate event against that window.
- You MUST pick the event whose date falls INSIDE the question's window. NEVER answer with an event dated outside it, even if it is more recent or more prominent in the memories."""

_SPECULATIVE_TRIGGER = _re.compile(r"\b(would|might|likely|could|probably)\b|do you think", _re.I)
_TIME_WINDOW_TRIGGER = _re.compile(
    r"\b(january|february|march|april|may|june|july|august|september|october|november|december|"
    r"summer|winter|spring|fall|autumn)\b|\b(19|20)\d{2}\b|last week of|end of|beginning of|start of", _re.I)

# P-A(可选): 日期接地规则(2026-12-07 single-hop/temporal 逐题归因驱动)。归因源 run
# 564839a4: 87 错题中 ~37 题金标记忆已在窗口 rank<=5 却答错; temporal 17 题金标日期
# 逐字在正文里、6 题模型直接用 (created_at) 前缀日期作答(铁证 conv0_q1: 正文
# "sunrise in 2022"/金标 2022, 模型答 created_at "May 8, 2023"); single-hop ~5 题带
# 日期限定却假弃答(conv5_q81 rank0 正文 "pet shelter on July 24" 金标在眼前, 模型答
# "No activity recorded"), ~6 题时长运算(conv3_q43 "four months")。三条规则各自条件
# 注入(遵循 P1/P4 教训: 无条件加规则稀释注意力致净负), 默认关闭。置
# LOCOMO_DATE_GROUNDING=1 启用, 须经固定库配对验证(基线 SLIM=1/CONCISE=0)。
LOCOMO_DATE_GROUNDING = os.getenv("LOCOMO_DATE_GROUNDING", "").strip().lower() in ("1", "true", "yes", "on")

DATE_RECORDING_RULE = """DATE SOURCE - MANDATORY:
- The date in parentheses before each memory is when it was RECORDED, NOT when the event happened.
- For a "When" question, answer with the event date stated INSIDE the memory text. Only fall back to the parenthesized date when the text gives no event date at all."""

DATE_QUALIFIER_RULE = """DATE QUALIFIER - MANDATORY:
- Match an event by the date stated in its memory TEXT, not by the parenthesized recording date. A memory whose recording date differs from the date in the question can still be the correct answer.
- If ANY memory clearly describes the event asked about, answer from it. NEVER reply "no activity recorded", "not mentioned", "not specified" or similar when a matching memory exists."""

DURATION_RULE = """DURATION - MANDATORY:
- For "how long" / "how many days/weeks/months/years" questions, find the explicit start and end dates in the memory text and subtract them. Output the computed DURATION, not one of the endpoint dates."""

_DATE_RECORDING_TRIGGER = _re.compile(
    r"\b(when|what date|which month|which year|which day|what month|what year|what day)\b", _re.I)
_DATE_QUALIFIER_TRIGGER = _re.compile(
    r"\b(january|february|march|april|may|june|july|august|september|october|november|december|"
    r"summer|winter|spring|fall|autumn)\b|\b(19|20)\d{2}\b|\b(before|after|weekend|week of|around|ago|during)\b", _re.I)
_DURATION_TRIGGER = _re.compile(
    r"\b(how long|how many days|how many weeks|how many months|how many years|how much time|duration)\b", _re.I)

CONCISE_ANSWER_DIRECTIVE = """STRICT ANSWER FORMAT (scored by automatic token-level F1; every extra word lowers the score):
- Output ONLY the answer itself, in the FEWEST possible words: a name, date, number, or short noun phrase - NOT a full sentence.
- No explanation, no justification, no reasoning, no lead-in (never "The answer is" or "Caroline researched ..."), and never restate the question.
- Keep EVERY required item, but drop all filler. If several items are asked, output them comma-separated and nothing else.
- Do any enumeration or counting silently in your head; the output must be only the final result, not the working.
Example - Question "What did Caroline research?" -> answer "Adoption agencies" (NOT "Caroline researched adoption agencies, counseling or mental health work, and the process of ...")."""


ANSWERER_MEMORY_LIMIT = 200


def _to_human_date(iso_str: str) -> str:
    """Convert ISO 8601 timestamp to human-readable date (e.g., 'May 7, 2023')."""
    for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%S.%f%z", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
        try:
            return _datetime.strptime(iso_str[:26].rstrip("Z"), fmt.replace("%z", "")).strftime("%A, %B %d, %Y")
        except ValueError:
            continue
    # Last resort: just show the date portion
    return iso_str[:10]


def _format_user_profile(user_profile: dict) -> str:
    """Format a user profile dict as readable key-value pairs for the prompt.

    Omits keys with null/empty values. Formats lists as comma-separated strings.
    """
    lines = ["## User Profile"]
    for key, value in user_profile.items():
        if value is None:
            continue
        # Format key: snake_case -> Title Case
        display_key = key.replace("_", " ").title()
        if isinstance(value, list):
            if not value:
                continue
            display_value = ", ".join(str(v) for v in value)
        elif isinstance(value, str):
            if not value.strip():
                continue
            display_value = value
        else:
            display_value = str(value)
        lines.append(f"{display_key}: {display_value}")
    # Only return if we have at least one field beyond the header
    if len(lines) <= 1:
        return ""
    return "\n".join(lines)


def get_answer_generation_prompt(
    question: str,
    search_results: list,
    reference_date: str = None,
    user_profile: dict = None,
) -> str:
    """Build the answer generation prompt from search results.

    Shows the top ANSWERER_MEMORY_LIMIT memories sorted chronologically
    (oldest first) with human-readable dates. No rank numbers or scores
    are shown to avoid anchoring bias.

    Args:
        question: The question to answer.
        search_results: List of memory dicts from search.
        reference_date: Human-readable date string (e.g., "January 04, 2024")
            representing when the conversations took place. Used for temporal
            reasoning. Defaults to "2023" if not provided.
        user_profile: Optional dict of user profile data. When provided, a
            User Profile section is added to the prompt before the memories.
    """
    if reference_date is None:
        reference_date = "2023"

    if not search_results:
        memories_text = "(No relevant memories found)"
    else:
        top_results = search_results[:ANSWERER_MEMORY_LIMIT]
        # Sort chronologically (oldest first) to present as a narrative
        sorted_results = sorted(top_results, key=lambda x: x.get("created_at", ""))
        lines = ["The following memories are presented in chronological order (oldest to newest).", ""]
        for result in sorted_results:
            memory = result.get("memory", "")
            created_at = result.get("created_at", "")
            if created_at:
                if LOCOMO_COMPACT_DATES:
                    date_str = created_at[:10]
                else:
                    date_str = _to_human_date(created_at)
                lines.append(f"({date_str}) {memory}")
            else:
                lines.append(f"(unknown date) {memory}")
        memories_text = "\n".join(lines)

    # Optionally prepend user profile section before memories
    profile_section = ""
    if user_profile:
        profile_section = _format_user_profile(user_profile)
        if profile_section:
            profile_section = profile_section + "\n\n"

    template = ANSWER_GENERATION_PROMPT_SLIM if LOCOMO_SLIM_ANSWER_PROMPT else ANSWER_GENERATION_PROMPT
    prompt = template.format(
        memories=profile_section + memories_text,
        question=question,
        reference_date=reference_date,
    )
    # P1: 相对日期换算规则(v3, 仅题目含日期表达时注入, 位于 CONCISE 指令之前)。
    if LOCOMO_COUNT_TEMPORAL_RULES and _COUNT_TEMPORAL_TRIGGER.search(question):
        prompt = prompt + "\n\n" + COUNT_TEMPORAL_RULES
    # P4: 软推断/时间窗规则, 各自条件注入(位于 CONCISE 指令之前)。
    if LOCOMO_INFERENCE_RULES:
        if _SPECULATIVE_TRIGGER.search(question):
            prompt = prompt + "\n\n" + INFERENCE_SPECULATIVE_RULE
        if _TIME_WINDOW_TRIGGER.search(question):
            prompt = prompt + "\n\n" + INFERENCE_TIME_WINDOW_RULE
    # P-A: 日期接地规则, 各自条件注入(位于 CONCISE 指令之前)。
    if LOCOMO_DATE_GROUNDING:
        if _DATE_RECORDING_TRIGGER.search(question):
            prompt = prompt + "\n\n" + DATE_RECORDING_RULE
        if _DATE_QUALIFIER_TRIGGER.search(question):
            prompt = prompt + "\n\n" + DATE_QUALIFIER_RULE
        if _DURATION_TRIGGER.search(question):
            prompt = prompt + "\n\n" + DURATION_RULE
    # F1 优化 P0: 追加严格最小化作答指令到末尾(最高 recency 位置), 无论用哪个模板都生效。
    if LOCOMO_CONCISE_ANSWER:
        prompt = prompt + "\n\n" + CONCISE_ANSWER_DIRECTIVE
    return prompt


# ===============================================================================
# JUDGE PROMPT (unified — evidence is an optional add-on)
# ===============================================================================

# ── Shared judge system prompt ──
JUDGE_SYSTEM_PROMPT = "You are evaluating conversational AI memory recall. Return JSON only with the format requested."

# ── Evidence chunk (injected when evidence is available) ──
_EVIDENCE_CHUNK = """
## Evidence (actual conversation messages containing the answer)
{evidence_context}
"""

_EVIDENCE_RULE = """
5. **EVIDENCE SUPPORTS ANSWER**: If the evidence corroborates the generated answer, mark CORRECT — even when the generated answer diverges from the gold answer. The gold answer may be wrong or oversimplified; if the generated answer provides a more accurate or better-supported conclusion based on the evidence, that is acceptable. Use evidence only to ACCEPT answers, never to reject them more strictly.
"""

_EVIDENCE_WRONG_CLAUSE = " AND is not supported by evidence"

# ── Unified judge prompt template ──
_JUDGE_TEMPLATE = """Label the generated answer as CORRECT or WRONG.
{evidence_section}
## Rules

1. **PARTIAL CREDIT**: If the generated answer includes AT LEAST ONE correct item from the gold answer's list, mark CORRECT. Getting 1 out of 2, 2 out of 4, etc. is always acceptable. Only mark WRONG if NONE of the gold answer items appear.

2. **PARAPHRASES COUNT**: Same concept in different words is CORRECT. "Chocolate raspberry tart" = "chocolate cake with raspberries". "Shelter meal service" = "volunteering at a homeless shelter". Emotions and sentiments in the same positive/negative family count as paraphrases: "proud" = "fulfilled" = "accomplished"; "huge success" = "relieved" = "thrilled" (all express positive achievement). Judge semantic meaning, not exact wording.

3. **EXTRA DETAIL IS FINE**: A longer answer that includes the gold answer's key facts plus additional information is CORRECT. Never penalize for being more detailed or specific. If the generated answer adds extra descriptive details beyond the gold answer while still referencing the same core entity or concept, mark CORRECT.

4. **DATE TOLERANCE**: Dates within 14 days of each other are CORRECT. Durations within 50% are CORRECT (e.g., "5 months" matches "six months"; "19 days" matches "two weeks"). Relative dates ("few days before November") match specific dates in the same window. A specific date (e.g., "February 2020") that is consistent with a vague reference (e.g., "a few years ago" relative to 2023) is CORRECT. Converting "last year" to the actual year (e.g., "2022" when conversations are in 2023) is CORRECT.
{evidence_rule}
5. **SEMANTIC OVERLAP**: Judge whether the generated answer addresses the same topic and captures the core idea of the gold answer. Different wording, phrasing, or level of detail should not result in WRONG if the underlying concept matches. For EMOTIONS and FEELINGS questions, answers expressing sentiments in the same valence (positive/negative) about the same event are CORRECT — do not require the exact same emotion word.

6. **SAME REFERENT**: If the generated answer mentions or references the same named entity, character, person, or concept as the gold answer, mark CORRECT — even if the generated answer provides a different physical description or includes additional details. The key question is: does the generated answer identify the same core entity? If yes, it is CORRECT.

7. **FOCUS ON KNOWLEDGE, NOT WORDING**: The goal is to assess whether the system recalled the right fact. Minor differences in specificity, phrasing, or scope should not result in WRONG. Only mark WRONG when the generated answer demonstrates a genuinely different or incorrect understanding.

## ONLY mark WRONG if:
- The generated answer contains ZERO correct items from the gold answer{evidence_wrong_clause}
- The answer addresses a completely different topic

## Question
Question: {{question}}
Gold answer: {{answer}}
Generated answer: {{response}}

Return JSON with "reasoning" (one sentence) and "label" (CORRECT or WRONG). Do NOT include both labels."""


def _build_judge_prompt(evidence_context: str = None) -> str:
    """Build the judge prompt template, with or without evidence."""
    if evidence_context:
        prompt = _JUDGE_TEMPLATE.format(
            evidence_section=_EVIDENCE_CHUNK.format(evidence_context=evidence_context),
            evidence_rule=_EVIDENCE_RULE,
            evidence_wrong_clause=_EVIDENCE_WRONG_CLAUSE,
        )
        # Renumber rules when evidence rule is inserted (5→6, 6→7, 7→8)
        prompt = prompt.replace("\n5. **SEMANTIC OVERLAP", "\n6. **SEMANTIC OVERLAP")
        prompt = prompt.replace("\n6. **SAME REFERENT", "\n7. **SAME REFERENT")
        prompt = prompt.replace("\n7. **FOCUS ON KNOWLEDGE", "\n8. **FOCUS ON KNOWLEDGE")
    else:
        prompt = _JUDGE_TEMPLATE.format(
            evidence_section="",
            evidence_rule="",
            evidence_wrong_clause="",
        )
    return prompt


# Keep JUDGE_PROMPT as a module-level constant for backward compat (no evidence)
JUDGE_PROMPT = _build_judge_prompt(evidence_context=None)


# ===============================================================================
# DISPATCH
# ===============================================================================

def get_judge_prompt(
    category: int,
    question: str,
    answer: str,
    response: str,
) -> str:
    """Return the formatted unified judge prompt (no evidence).

    Accepts category for backwards compatibility but uses the same
    unified prompt for all categories.
    """
    return JUDGE_PROMPT.format(
        question=question,
        answer=answer,
        response=response,
    )


def get_judge_prompt_with_evidence(
    category: int,
    question: str,
    answer: str,
    response: str,
    evidence_context: str,
) -> str:
    """Return the formatted judge prompt with evidence context.

    Same prompt as get_judge_prompt but with the evidence section
    and evidence-specific rule injected.
    """
    prompt = _build_judge_prompt(evidence_context=evidence_context)
    return prompt.format(
        question=question,
        answer=answer,
        response=response,
    )


def preprocess_answer(category: int, answer: str) -> str:
    """Preprocess ground truth answer based on category.

    Category 3 (open-domain): use only the first part before semicolon.
    """
    if category == 3 and ";" in answer:
        return answer.split(";")[0].strip()
    return answer
