from enum import Enum
from pydantic import BaseModel, Field, model_validator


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
    total_factual_claims: int = Field(
        ge=0,
        description=(
            "Number of factual claims in the response. Ignore greetings, "
            "hedging, and purely stylistic statements."
        ),
    )
    supported_claims: int = Field(
        ge=0,
        description="Number of factual claims directly supported by the provided sources.",
    )
    unsupported_claims: int = Field(
        ge=0,
        description="Number of factual claims not supported by the provided sources.",
    )
    contradicted_claims: int = Field(
        ge=0,
        description="Number of factual claims that conflict with the provided sources.",
    )
    unverifiable_claims: int = Field(
        ge=0,
        description=(
            "Number of claims that may be true but cannot be verified from the "
            "provided sources."
        ),
    )

    @model_validator(mode="after")
    def validate_claim_counts(self):
        classified_claims = (
            self.supported_claims
            + self.unsupported_claims
            + self.contradicted_claims
            + self.unverifiable_claims
        )

        if classified_claims > self.total_factual_claims:
            raise ValueError(
                "supported + unsupported + contradicted + unverifiable "
                "cannot exceed total_factual_claims"
            )

        return self    


class LinkAssessment(BaseModel):
    suggested_link_count: int = Field(
        ge=0,
        description="Number of documentation links suggested in the response.",
    )
    relevant_link_count: int = Field(
        ge=0,
        description="Number of suggested documentation links relevant to the user's query.",
    )
    irrelevant_link_count: int = Field(
        ge=0,
        description=(
            "Number of suggested documentation links that are not relevant to "
            "the user's query."
        ),
    )
    malformed_or_dead_link_count: int = Field(
        ge=0,
        description="Number of suggested links that are malformed, invalid, or unavailable.",
    )
    missing_primary_doc: bool = Field(
        description=(
            "True if the response omits an obvious canonical doc needed to "
            "answer the query."
        ),
    )
    missing_secondary_doc: bool = Field(
        description=(
            "True if the response includes the primary doc but omits a useful "
            "supporting doc."
        ),
    )

    @model_validator(mode="after")
    def validate_link_counts(self):
        classified_links = (
            self.relevant_link_count
            + self.irrelevant_link_count
            + self.malformed_or_dead_link_count
        )

        if classified_links > self.suggested_link_count:
            raise ValueError(
                "relevant + irrelevant + malformed_or_dead "
                "cannot exceed suggested_link_count"
            )

        return self    


class SourceUrlValidity(BaseModel):
    source_url_count: int = Field(
        ge=0,
        description="Total number of source URLs supplied with the answer record.",
    )
    valid_source_url_count: int = Field(
        ge=0,
        description=(
            "Number of supplied source URLs that are already absolute and valid, "
            "or become valid after canonicalization."
        ),
    )
    partial_source_url_count: int = Field(
        ge=0,
        description=(
            "Number of supplied source URLs that are relative docs paths, such "
            "as '/models/reports/create-a-report'."
        ),
    )
    malformed_source_url_count: int = Field(
        ge=0,
        description=(
            "Number of supplied source URLs that cannot be interpreted as either "
            "an absolute URL or a relative docs path."
        ),
    )
    canonicalization_failed_count: int = Field(
        ge=0,
        description=(
            "Number of partial source URLs that could not be converted into "
            "valid canonical documentation URLs."
        ),
    )

    @model_validator(mode="after")
    def validate_source_url_counts(self):
        raw_classified = (
            self.valid_source_url_count
            + self.malformed_source_url_count
        )

        if raw_classified > self.source_url_count:
            raise ValueError(
                "valid_source_url_count + malformed_source_url_count "
                "cannot exceed source_url_count"
            )

        if self.partial_source_url_count > self.source_url_count:
            raise ValueError(
                "partial_source_url_count cannot exceed source_url_count"
            )

        if self.canonicalization_failed_count > self.partial_source_url_count:
            raise ValueError(
                "canonicalization_failed_count cannot exceed partial_source_url_count"
            )

        return self

class BinaryFlags(BaseModel):
    hallucinated_or_unsupported_claim: bool = Field(
        description="True if any important claim is unsupported or invented.",
    )
    contradicted_by_sources: bool = Field(
        description="True if any important claim conflicts with the provided sources.",
    )
    irrelevant_doc_link: bool = Field(
        description="True if any suggested documentation link is irrelevant.",
    )
    missing_important_doc_link: bool = Field(
        description="True if a key documentation link is absent.",
    )
    dead_or_malformed_link: bool = Field(
        description="True if any suggested link is broken, unavailable, or malformed.",
    )
    wrong_product_or_feature_area: bool = Field(
        description="True if the answer or links refer to the wrong product or feature area.",
    )
    overconfident_when_uncertain: bool = Field(
        description=(
            "True if the response states uncertain, unsupported, or unverifiable "
            "information as fact."
        ),
    )
    answer_too_generic: bool = Field(
        description=(
            "True if the answer is broadly plausible but not specific enough to "
            "the user's query."
        ),
    )
    should_have_asked_clarifying_question: bool = Field(
        description=(
            "True if the query lacks necessary details and the agent should have "
            "asked a follow-up before answering."
        ),
    )


class PassFail(str, Enum):
    pass_ = "pass"
    fail = "fail"
    needs_human_review = "needs_human_review"


class DocumentationJudgeOutput(BaseModel):
    unique_id: str = Field(
        description="The unique ID of the evaluated answer record.",
    )
    difficulty: Difficulty = Field(
        description="Intrinsic difficulty of answering the query correctly from documentation.",
    )
    answerability: Answerability = Field(
        description=(
            "Whether the query can be answered from the provided sources, broader "
            "documentation, or requires clarification or human judgment."
        ),
    )
    version_sensitivity: VersionSensitivity = Field(
        description=(
            "Whether correctness depends on version, date, platform, package, "
            "model, product tier, or feature availability."
        ),
    )
    response_actionability: ResponseActionability = Field(
        description=(
            "How directly the response gives the user a usable answer, "
            "explanation, or next step."
        ),
    )
    citation_alignment: CitationAlignment = Field(
        description=(
            "Whether cited or suggested sources support the claims they are used "
            "to support."
        ),
    )
    response_link_source_match: ResponseLinkSourceMatch = Field(
        description=(
            "Whether documentation links in the response match the supplied "
            "sources after URL canonicalization."
        ),
    )
    primary_failure_mode: PrimaryFailureMode = Field(
        description=(
            "The single most important failure mode. Use 'none' if the answer is "
            "substantively correct, grounded, and appropriately linked."
        ),
    )
    claim_support: ClaimSupport = Field(
        description=(
            "Counts of factual claims and whether they are supported, unsupported, "
            "contradicted, or unverifiable."
        ),
    )
    link_assessment: LinkAssessment = Field(
        description=(
            "Counts and quality assessment for documentation links suggested in "
            "the response."
        ),
    )
    source_url_validity: SourceUrlValidity = Field(
        description=(
            "Deterministic URL hygiene counts for supplied sources before "
            "semantic judging."
        ),
    )
    binary_flags: BinaryFlags = Field(
        description="Boolean indicators for common answer and citation failure patterns.",
    )
    pass_fail: PassFail = Field(
        description=(
            "Overall core-quality judgment based only on factual correctness, "
            "source support, query satisfaction, and link relevance."
        ),
    )
    short_rationale: str = Field(
        min_length=1,
        max_length=1000,
        description=(
            "Two to four sentences explaining the judgment using evidence from "
            "the query, response, and sources. Do not use resolutionStatus."
        ),
    )