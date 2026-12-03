"""Core data structures for the matching pipeline."""

from dataclasses import dataclass, field


@dataclass
class Job:
    """A job description and its extracted requirements."""

    id: str
    title: str
    description: str
    required_skills: set = field(default_factory=set)


@dataclass
class Candidate:
    """A candidate resume and its extracted skill set."""

    id: str
    name: str
    resume_text: str
    skills: set = field(default_factory=set)


@dataclass
class MatchResult:
    """The outcome of matching one candidate against one job."""

    candidate_id: str
    job_id: str
    overall: float = 0.0
    keyword: float = 0.0
    semantic: float = 0.0
    skill: float = 0.0
    matched_skills: set = field(default_factory=set)
    missing_skills: set = field(default_factory=set)
    rank: int = 0
    explanation: str = ""
