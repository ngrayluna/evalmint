from enum import Enum
from pydantic import BaseModel, Field

class Difficulty(str, Enum):
    single_page_lookup = "single_page_lookup"
    single_page_interpretation = "single_page_interpretation"
    multi_page_lookup = "multi_page_lookup"
    multi_hop_synthesis = "multi_hop_synthesis"
    version_specific_nuance = "version_specific_nuance"
    troubleshooting_diagnosis = "troubleshooting_diagnosis"
    requires_external_context = "requires_external_context"

class Answerability(str, Enum):
    answerable_from_provided_sources = "answerable_from_provided_sources"
    answerable_from_docs_but_sources_missing = "answerable_from_docs_but_sources_missing"
    partially_answerable_from_docs = "partially_answerable_from_docs"
    not_in_docs = "not_in_docs"
    requires_clarification = "requires_clarification"
    requires_policy_or_human_judgment = "requires_policy_or_human_judgment"

class VersionSensitivity(str, Enum):
    not_version_sensitive = "not_version_sensitive"
    version_sensitive_but_handled = "version_sensitive_but_handled"
    version_sensitive_not_handled = "version_sensitive_not_handled"
    version_unknown = "version_unknown"

class ResponseActionability(str, Enum):
    direct_action_given = "direct_action_given"
    partial_action_given = "partial_action_given"
    only_links_given = "only_links_given"
    conceptual_only = "conceptual_only"
    not_actionable = "not_actionable"

class CitationAlignment(str, Enum):
    aligned = "aligned"
    partially_aligned = "partially_aligned"
    misaligned = "misaligned"
    no_source_mapping = "no_source_mapping"
    no_sources_provided = "no_sources_provided"

class ResponseLinkSourceMatch(str, Enum):
    all_response_links_match_sources = "all_response_links_match_sources"
    some_response_links_match_sources = "some_response_links_match_sources"
    no_response_links_match_sources = "no_response_links_match_sources"
    no_response_links = "no_response_links"

class PrimaryFailureMode(str, Enum):
    none = "none"
    retrieval_failure = "retrieval_failure"
    wrong_doc_selected = "wrong_doc_selected"
    unsupported_generation = "unsupported_generation"
    contradicts_docs = "contradicts_docs"
    incomplete_answer = "incomplete_answer"
    misread_user_intent = "misread_user_intent"
    needs_clarification_but_answered_anyway = "needs_clarification_but_answered_anyway"
    docs_gap = "docs_gap"
    stale_or_version_mismatch = "stale_or_version_mismatch"

class ClaimSupport(BaseModel):
    total_factual_claims: int = Field(ge=0)
    supported_claims: int = Field(ge=0)
    unsupported_claims: int = Field(ge=0)
    contradicted_claims: int = Field(ge=0)
    unverifiable_claims: int = Field(ge=0)

class LinkAssessment(BaseModel):
    suggested_link_count: int = Field(ge=0)
    relevant_link_count: int = Field(ge=0)
    irrelevant_link_count: int = Field(ge=0)
    malformed_or_dead_link_count: int = Field(ge=0)
    missing_primary_doc: bool
    missing_secondary_doc: bool

class SourceUrlValidity(BaseModel):
    source_url_count: int = Field(ge=0)
    valid_source_url_count: int = Field(ge=0)
    partial_source_url_count: int = Field(ge=0)
    malformed_source_url_count: int = Field(ge=0)
    canonicalization_failed_count: int = Field(ge=0)

class BinaryFlags(BaseModel):
    hallucinated_or_unsupported_claim: bool
    contradicted_by_sources: bool
    irrelevant_doc_link: bool
    missing_important_doc_link: bool
    dead_or_malformed_link: bool
    wrong_product_or_feature_area: bool
    overconfident_when_uncertain: bool
    answer_too_generic: bool
    should_have_asked_clarifying_question: bool

class PassFail(str, Enum):
    pass_ = "pass"
    fail = "fail"
    needs_human_review = "needs_human_review"

class ShortRationale(str):
    rationale: str = Field(min_length=1, max_length=500, description="A short rationale for the evaluation result.")
    
class DocumentationJudgeOutput(BaseModel):
    unique_id: str
    difficulty: Difficulty
    answerability: Answerability
    version_sensitivity: VersionSensitivity
    response_actionability: ResponseActionability
    citation_alignment: CitationAlignment
    response_link_source_match: ResponseLinkSourceMatch
    primary_failure_mode: PrimaryFailureMode
    claim_support: ClaimSupport
    link_assessment: LinkAssessment
    source_url_validity: SourceUrlValidity
    binary_flags: BinaryFlags
    pass_fail: PassFail
    short_rationale: ShortRationale