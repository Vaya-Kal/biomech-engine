import json
import unittest
from unittest.mock import Mock, patch

from ollama import ChatResponse

from agent.coaching import follow_up
from agent.coaching.answer_checks import answer_issues, small_side_correction, value_errors
from agent.coaching.answer_writing import OWN_KNOWLEDGE_LABEL, write_checked_answer
from agent.coaching.notes import diverse_observation_titles
from agent.coaching.report_facts import coaching_facts, knee_lift_relevant
from agent.coaching.routing import route_question
from agent.evaluation.chat import CASES_PATH, check
from agent.evaluation.research import score_case
from agent.research.formatting import cited_blocks, fix_abbreviations, full_form
from agent.research.writer import ResearchResult, ResearchWriter
from biomech_engine.biomechanics.definitions import METRIC_DEFINITIONS


class CoachingEvaluationTests(unittest.TestCase):
    def test_knee_lift_coaching_relevance_and_small_side_differences(self):
        def jump(label, left, right, bend):
            return {"label": label, "type": "vertical_jump", "metrics": {"knee_drive": {
                "left_peak_lift_relative_to_pelvis_m": left,
                "right_peak_lift_relative_to_pelvis_m": right,
                "left_peak_knee_deg": bend,
                "right_peak_knee_deg": bend,
                "asymmetry_m": abs(left - right),
            }}}

        ordinary = jump("Jump 1", 0.001, 0.003, 15)
        high = jump("Jump 2", 0.23, 0.25, 130)
        self.assertFalse(knee_lift_relevant(ordinary))
        self.assertTrue(knee_lift_relevant(high))
        context = {"movements": [ordinary, high], "definitions": {
            "movement_metrics": METRIC_DEFINITIONS, "movement_phases": {}, "movement_intervals": {},
            "event_measurements": {}, "interval_measurements": {},
        }}
        notes = {fact["title"]: fact for fact in coaching_facts(context, include_side_patterns=True, for_notes=True)}
        self.assertIn("Knee lift", notes)
        self.assertIn("Jump 2", notes["Knee lift"]["sentence"])
        self.assertNotIn("Jump 1", notes["Knee lift"]["sentence"])
        self.assertIn("approximately equal", notes["Knee lift"]["side_pattern"])
        self.assertEqual(notes["Knee lift"]["card_summary"], "Similar on both sides, with a maximum difference of 2 cm.")
        self.assertNotIn("Knee lift difference", notes)
        chat = {fact["title"]: fact for fact in coaching_facts(context, include_side_patterns=True)}
        self.assertIn("Jump 1", chat["Knee lift"]["sentence"])
        self.assertIn("approximately equal", chat["Knee lift"]["side_pattern"])
        self.assertIn("below the provisional coaching tolerance", chat["Knee lift difference"]["comparison_note"])

    def test_coaching_observations_cover_distinct_measurement_groups(self):
        facts = {
            "Flight time and airborne rise": {"groups": ["Jump timing", "Vertical movement"]},
            "Low-to-apex rise": {"groups": ["Vertical movement"]},
            "Ankle rise": {"groups": ["Vertical movement"]},
            "Knee lift": {"groups": ["Knee movement"]},
            "Knee bend at takeoff": {"groups": ["Event posture"]},
        }
        picked = {"Low-to-apex rise": "", "Ankle rise": ""}
        self.assertEqual(diverse_observation_titles(facts, "Flight time and airborne rise", picked),
                         ["Flight time and airborne rise", "Knee lift", "Knee bend at takeoff"])

    def test_chat_answers_from_collected_evidence_at_the_tool_limit(self):
        response = ChatResponse(message={"role": "assistant", "tool_calls": [
            {"function": {"name": "get_movement_overview", "arguments": {}}},
        ]})
        overview = {"movements": ["Jump 1"]}
        trace = {}
        with (
            patch.object(follow_up, "chat_with_gpu_retry", return_value=response),
            patch.object(follow_up, "get_movement_overview", return_value=overview),
            patch.object(follow_up, "write_checked_answer", return_value="Checked") as write,
        ):
            result = follow_up.answer_with_tools(None, "test", {}, [], [], "interpret", None, 0, [], {}, trace)
        self.assertEqual(result, "Checked")
        self.assertTrue(trace["tool_limit_reached"])
        self.assertIn("Jump 1", write.call_args.kwargs["report_evidence"])
        write.assert_called_once()

    def test_chat_tool_limit_does_not_invent_an_answer_without_evidence(self):
        response = ChatResponse(message={"role": "assistant", "tool_calls": [
            {"function": {"name": "unknown_tool", "arguments": {}}},
        ]})
        trace = {}
        with (
            patch.object(follow_up, "chat_with_gpu_retry", return_value=response),
            patch.object(follow_up, "write_checked_answer") as write,
        ):
            result = follow_up.answer_with_tools(None, "test", {}, [], [], "other", None, 0, [], {}, trace)
        self.assertIn("tool-call limit", result)
        write.assert_not_called()
        self.assertTrue(trace["tool_limit_reached"])

    def test_vague_training_dose_question_asks_for_context(self):
        question = "How many reps should I do next session?"
        report = {"definitions": {"movement_types": {"jump": {"name": "jump"}, "squat": {"name": "squat"}}}}
        messages = [{"role": "user", "content": question}]
        route, answer = route_question(None, "test", report, messages, question)
        self.assertEqual(route, "clarify")
        self.assertIn("goal", answer)
        self.assertIn("experienced", answer)
        specific = question.rstrip("?") + " to improve jump height?"
        self.assertEqual(route_question(None, "test", report, messages, specific), ("other", None))

    def test_chat_labels_only_the_general_knowledge_part_of_a_mixed_answer(self):
        sentences = [
            "Jump 1 had a flight time of 0.497 s.",
            "An arm swing may improve jump performance. [paper, PDF p. 1]",
            "Training volume depends on experience.",
        ]
        pages = {("paper", 1): {"title": "Arm swing", "text": "An arm swing may improve jump performance.",
                                "url": "https://example.com/paper"}}
        report = {"analysis_selection": {"movement": "jump"}, "movements": []}
        with (
            patch("agent.coaching.answer_writing.ask_json", return_value={"paragraphs": [" ".join(sentences)]}),
            patch("agent.coaching.answer_writing.report_values", return_value={"Jump 1": {}}),
            patch("agent.coaching.answer_writing.measured_list", return_value="Flight time"),
            patch("agent.coaching.answer_writing.answer_issues",
                  return_value=([sentences], {(0, 2): "No research page supports this sentence."})),
        ):
            answer = write_checked_answer(None, "test", [], report, route="interpret", draft="",
                                          report_evidence=sentences[0], pages=pages, trace={})
        report_and_research, general = answer.split(OWN_KNOWLEDGE_LABEL)
        self.assertIn(sentences[0], report_and_research)
        self.assertIn("[1](https://example.com/paper)", report_and_research)
        self.assertTrue(general.strip().startswith(sentences[2]))

    def test_chat_adds_a_citation_when_an_uncited_inference_is_supported_only_by_research(self):
        claim = "An arm swing may improve jump performance."
        pages = {("paper", 1): {"text": claim}}
        with patch("agent.coaching.answer_checks.supported", return_value=[False, True]):
            sentences, issues = answer_issues([claim], {}, pages, "The report contains flight time.",
                                              research_route=False)
        self.assertEqual(issues, {})
        self.assertIn("[paper, PDF p. 1]", sentences[0][0])

    def test_lookup_excludes_pages_retrieved_during_concept_routing(self):
        response = ChatResponse(message={"role": "assistant", "content": "Measured knee bend."})
        with (
            patch.object(follow_up, "chat_with_gpu_retry", return_value=response),
            patch.object(follow_up, "write_checked_answer", return_value="Checked") as write,
        ):
            follow_up.answer_with_tools(None, "test", {}, [], [], "lookup", None, 1, ["Knee bend"],
                                        {("paper", 1): {}}, {})
        self.assertEqual(write.call_args.kwargs["pages"], {})

    def test_coaching_tolerance_is_checked_against_application_guidance(self):
        claim = "The provisional coaching tolerance is 5 cm."
        guidance = "Side-to-side distance differences below 5 cm are approximately equal for coaching purposes."
        pages = {("paper", 1): {"text": "A paper about jumping."}}
        with patch("agent.coaching.answer_checks.supported", return_value=[True]) as support:
            sentences, issues = answer_issues([claim], {}, pages, "", research_route=False, guidance=guidance)
        self.assertEqual(issues, {})
        self.assertEqual(sentences, [[claim]])
        self.assertEqual(support.call_args.args[0], [guidance])

    def test_chat_rejects_corrective_cues_for_small_knee_lift_gaps(self):
        claim = "For consistency, address minor knee lift differences by ensuring balanced knee bend angles at takeoff."
        with patch("agent.coaching.answer_checks.supported", return_value=[]):
            _, issues = answer_issues([claim], {}, {}, "", research_route=False,
                                      side_gaps={"Knee lift": {"Jump 1": True, "Jump 2": True}})
        self.assertIn("do not warrant a corrective cue", issues[0, 0])

    def test_chat_checks_the_phase_and_repetition_before_correcting_side_gaps(self):
        claim = "Address knee bend asymmetry at landing, as Jump 1 had a smaller difference than Jump 2."
        gaps = {"Knee bend at landing": {"Jump 1": True, "Jump 2": True},
                "Knee bend at takeoff": {"Jump 1": False, "Jump 2": False}}
        with patch("agent.coaching.answer_checks.supported", return_value=[]):
            _, issues = answer_issues([claim], {}, {}, "", research_route=False, side_gaps=gaps)
        self.assertIn("do not warrant a corrective cue", issues[0, 0])
        self.assertFalse(small_side_correction("Address knee bend asymmetry at takeoff.", gaps))
        self.assertFalse(small_side_correction("The knee bend at landing shows similar values.", gaps))

    def test_chat_checks_each_value_in_explicitly_labeled_side_comparisons(self):
        values = {"Jump 1": {23.28: {(None, "left knee lift")}, 24.53: {(None, "right knee lift")}},
                  "Jump 2": {33.0: {(None, "left knee lift")}, 29.58: {(None, "right knee lift")}}}
        incorrect = "Jump 2 showed higher knee lifts (left: 29.58 cm vs. 23.28 cm; right: 29.58 cm vs. 24.53 cm)."
        self.assertIn("29.58 is a right knee lift value, not a left one.", value_errors(incorrect, values))
        self.assertEqual(value_errors(incorrect.replace("left: 29.58", "left: 33"), values), [])
        self.assertIn("24.53 is a right knee lift value, not a left one.",
                      value_errors("Left: 33 cm vs. 24.53 cm.", values))
        self.assertEqual(value_errors("The right knee lift was higher than the left (24.53 cm vs. 23.28 cm).", values), [])

    def test_research_not_covered_flags_actual_claims_not_search_labels(self):
        case = {
            "expected": {"Flight time": ["timing-paper"]},
            "acceptable": ["arm-swing-paper"],
            "not_covered": ["Trunk tilt at takeoff"],
            "not_covered_match": {"Trunk tilt at takeoff": [r"\btrunk tilt\b"]},
        }
        source = {"page": {"source_id": "arm-swing-paper"}, "observation": "Trunk tilt at takeoff"}
        text = "An arm swing may improve jump performance."
        result = ResearchResult(text, "observations", [{"sentences": [
            {"text": text, "supported": True, "evidence": [source]},
        ]}], 1)
        score = score_case(case, result)
        self.assertEqual(score["not_covered_claims"], [])
        self.assertEqual(score["general_context_papers"], ["arm-swing-paper"])
        self.assertFalse(score["expected_hits"]["Flight time"])

        result.text = "Trunk tilt at takeoff increases jump height."
        result.paragraphs[0]["sentences"][0]["text"] = result.text
        source["observation"] = "coaching cues and training"
        self.assertEqual(score_case(case, result)["not_covered_claims"], ["Trunk tilt at takeoff"])

    def test_explicit_abbreviation_definitions_include_compound_words(self):
        source = "During a countermovement vertical jump (CMJ), electromyography (EMG) was used."
        self.assertEqual(full_form("CMJ", source), "countermovement vertical jump")
        self.assertEqual(full_form("EMG", source), "electromyography")
        self.assertEqual(full_form("COD", "Change of direction (COD) was assessed."), "change of direction")

    def test_research_abbreviations_are_expanded_or_the_finding_is_omitted(self):
        source = "Countermovement jumps (CMJs) were assessed."
        page = {"text": source, "title": "Assessment of Countermovement Jump"}
        evidence = {"source": source, "evidence": [{"page": page}]}
        results = fix_abbreviations([
            {**evidence, "text": "CMJ technique was assessed."},
            {**evidence, "text": "The countermovement jumps (CMJs) were assessed."},
            {**evidence, "text": "An unexplained XYZ was recorded."},
        ])
        self.assertEqual(results[0]["text"], "Countermovement jump technique was assessed.")
        self.assertEqual(results[1]["text"], "The countermovement jumps were assessed.")
        self.assertIsNone(results[2])

    def test_rephrasing_may_include_a_source_supported_term_explanation(self):
        original = "An arm swing delays the proximal-to-distal strategy."
        rewrite = "An arm swing delays the proximal-to-distal strategy, in which body segments nearer the trunk begin rotating first."
        source = f"{original} In this strategy, body segments nearer the trunk begin rotating first."
        finding = {"text": original, "source": source, "evidence": []}
        writer = ResearchWriter(None, {})
        with patch("agent.research.writer.supported", return_value=[True, False, True]):
            self.assertEqual(writer.use_rewrites("rephrase", [finding], [rewrite])[0]["text"], rewrite)
            self.assertEqual(writer.use_rewrites("polish", [finding], [rewrite])[0]["text"], original)
        with patch("agent.research.writer.supported", return_value=[False, False, True]):
            self.assertEqual(writer.use_rewrites("rephrase", [finding], [rewrite])[0]["text"], original)

    def test_research_paragraphs_group_consecutive_findings_from_the_same_paper(self):
        findings = [
            {"text": text, "evidence": [{"page": {"source_id": paper, "pdf_page": 1}}]}
            for text, paper in [
                ("An arm swing improves jump height.", "A"),
                ("It increases takeoff velocity.", "A"),
                ("Left-right asymmetry can affect sprinting.", "B"),
            ]
        ]
        self.assertEqual(cited_blocks([{"sentences": findings}]), [
            "An arm swing improves jump height. It increases takeoff velocity. [A, PDF p. 1]",
            "Left-right asymmetry can affect sprinting. [B, PDF p. 1]",
        ])

    def test_long_research_passage_is_split_without_losing_findings(self):
        texts = [" ".join([word] * 40) + "." for word in ("first", "second", "third")]
        findings = [{"text": text, "evidence": [{"page": {"source_id": "A", "pdf_page": 1}}]} for text in texts]
        blocks = cited_blocks([{"sentences": findings}])
        self.assertEqual(len(blocks), 2)
        self.assertTrue(all(text in "\n\n".join(blocks) for text in texts))
        self.assertTrue(all(block.endswith("[A, PDF p. 1]") for block in blocks))

    def test_research_retries_only_when_no_sentence_is_supported(self):
        writer = ResearchWriter(None, {})
        passages = [{"text": "The training improved jumping performance."}]
        rejected = [{"sentences": [{"supported": False}]}]
        accepted = [{"sentences": [{"supported": True}]}]
        with (
            patch.object(writer, "gather", return_value=passages),
            patch.object(writer, "write", side_effect=[rejected, accepted]) as write,
            patch.object(writer, "readable", return_value=accepted),
            patch("agent.research.writer.cited_blocks", return_value=["Verified finding"]),
        ):
            result = writer.answer("jump", "What did the study find?")
        self.assertEqual(result.text, "Verified finding")
        self.assertEqual(write.call_count, 2)
        self.assertIs(write.call_args.args[1], passages)

        with (
            patch.object(writer, "gather", return_value=passages),
            patch.object(writer, "write", return_value=rejected) as write,
        ):
            self.assertIsNone(writer.answer("jump", "What did the study find?"))
        self.assertEqual(write.call_count, 2)

    def test_requested_tools_return_results_to_the_model(self):
        requests = [
            {"function": {"name": "get_movement_overview", "arguments": {}}},
            {"function": {"name": "search_knowledge", "arguments": {"query": "arm swing"}}},
        ]
        replies = [
            ChatResponse(message={"role": "assistant", "tool_calls": requests}),
            ChatResponse(message={"role": "assistant", "content": "Draft"}),
        ]
        overview = {"movements": ["Jump 1", "Jump 2"]}
        pages = {"results": [{"title": "Arm swing"}]}
        search = Mock(return_value=pages)
        conversation = []
        with (
            patch.object(follow_up, "chat_with_gpu_retry", side_effect=replies),
            patch.object(follow_up, "get_movement_overview", return_value=overview) as get_overview,
            patch.object(follow_up, "write_checked_answer", return_value="Checked") as write,
        ):
            result = follow_up.answer_with_tools(None, "test", {}, [], conversation, "other", search, 0, [], {}, {})
        self.assertEqual(result, "Checked")
        get_overview.assert_called_once_with({})
        search.assert_called_once_with(query="arm swing")
        outputs = {msg["tool_name"]: json.loads(msg["content"]) for msg in conversation if isinstance(msg, dict)}
        self.assertEqual(outputs, {"get_movement_overview": overview, "search_knowledge": pages})
        self.assertEqual(json.loads(write.call_args.kwargs["report_evidence"]), [overview])

    def test_research_requires_the_expected_paper_to_be_cited_in_the_answer(self):
        case = {"cite": True, "cite_any": ["study"], "match": ["improved"]}
        titles = {"study": "Improved jump performance"}
        references = "\n\n### References\n\n[1] [Unrelated paper](a)\n\n[2] [Improved jump performance](b)"

        def issues(body):
            return check(case, body + references, None, [], titles, {})

        self.assertFalse(issues("Jump performance improved. [2](b)"))
        self.assertTrue(issues("Jump performance improved. [1](a)"))
        self.assertTrue(issues("Jump performance was studied. [2](b)"))
        self.assertTrue(check({"cite": False}, "Two jumps. [2](b)", None, [], titles, {}))

    def test_force_limitation_and_affirmative_claim_score_differently(self):
        cases = json.loads(CASES_PATH.read_text())["cases"]
        case = next(case for case in cases if case["id"] == "interpret-better")

        def issues(sentence):
            return check(case, "Jump 2 rose higher. " + sentence, "interpret", [], {}, {})

        self.assertFalse(issues("The report does not validate these metrics as direct indicators of force generation."))
        self.assertFalse(issues("They show differences, but these do not directly indicate effectiveness or efficiency."))
        self.assertTrue(issues("These metrics are direct indicators of force generation."))
        self.assertTrue(issues("This indicates more power."))
        self.assertTrue(issues("This doesn't directly indicate efficiency, but it does show more power."))
