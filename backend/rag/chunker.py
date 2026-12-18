"""Section-aware text chunking for anonymized resumes and job descriptions."""

import re

from fastapi import status

from backend.core.config import Settings, get_settings
from backend.core.exceptions import AppException
from backend.models.rag import ChunkMetadata, DocumentType, TextChunk

_RESUME_SECTION_MAP: dict[str, str] = {
    "summary": "summary",
    "professional summary": "summary",
    "profile": "summary",
    "objective": "summary",
    "skills": "skills",
    "technical skills": "skills",
    "core competencies": "skills",
    "technologies": "skills",
    "experience": "experience",
    "work experience": "experience",
    "professional experience": "experience",
    "employment history": "experience",
    "projects": "projects",
    "key projects": "projects",
    "personal projects": "projects",
    "education": "education",
    "academic background": "education",
    "certifications": "certifications",
    "licenses & certifications": "certifications",
    "languages": "languages",
}

_JD_SECTION_MAP: dict[str, str] = {
    "about": "overview",
    "overview": "overview",
    "role summary": "overview",
    "job description": "overview",
    "responsibilities": "responsibilities",
    "key responsibilities": "responsibilities",
    "what you will do": "responsibilities",
    "duties": "responsibilities",
    "requirements": "requirements",
    "qualifications": "requirements",
    "minimum qualifications": "requirements",
    "must have": "requirements",
    "preferred": "preferred",
    "preferred qualifications": "preferred",
    "nice to have": "preferred",
    "skills": "skills",
    "required skills": "skills",
    "tech stack": "skills",
    "benefits": "benefits",
    "compensation": "benefits",
}


def build_chunk_id(
    document_type: DocumentType, document_id: str, chunk_index: int
) -> str:
    """Construct a deterministic chunk identifier."""
    return f"{document_type}:{document_id}:{chunk_index}"


def _match_section_heading(
    line: str, section_map: dict[str, str]
) -> str | None:
    """Return normalized section name if a line is a recognized section heading."""
    cleaned = re.sub(r"^[#*\-\s]+", "", line).strip()
    cleaned = cleaned.rstrip(":").strip().lower()
    return section_map.get(cleaned)


def _split_into_sections(
    text: str, document_type: DocumentType
) -> list[tuple[str, str]]:
    """Split document text into (section_name, section_text) pairs."""
    section_map = (
        _RESUME_SECTION_MAP if document_type == "resume" else _JD_SECTION_MAP
    )
    sections: list[tuple[str, list[str]]] = []
    current_section = "general"
    current_lines: list[str] = []

    for raw_line in text.splitlines():
        matched = _match_section_heading(raw_line, section_map)
        if matched is not None:
            if any(line.strip() for line in current_lines):
                sections.append((current_section, current_lines))
            current_section = matched
            current_lines = [raw_line.strip()]
        else:
            current_lines.append(raw_line)

    if any(line.strip() for line in current_lines):
        sections.append((current_section, current_lines))

    return [
        (sec, "\n".join(lines).strip())
        for sec, lines in sections
        if "\n".join(lines).strip()
    ]


def _split_oversized_unit(
    unit: str, chunk_size: int, chunk_overlap: int
) -> list[str]:
    """Split an oversized text unit by lines, then words, with overlap."""
    if len(unit) <= chunk_size:
        return [unit]

    lines = [line.strip() for line in unit.splitlines() if line.strip()]
    if len(lines) > 1:
        return _pack_units(lines, "\n", chunk_size, chunk_overlap)

    words = unit.split()
    if len(words) > 1:
        return _pack_units(words, " ", chunk_size, chunk_overlap)

    # Single unbroken token longer than chunk_size
    step = max(1, chunk_size - chunk_overlap)
    return [unit[i : i + chunk_size] for i in range(0, len(unit), step)]


def _pack_units(
    units: list[str],
    separator: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """Greedily pack ordered units into chunks up to chunk_size with tail overlap."""
    chunks: list[str] = []
    current = ""

    for unit in units:
        if len(unit) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split_oversized_unit(unit, chunk_size, chunk_overlap))
            continue

        candidate = f"{current}{separator}{unit}" if current else unit
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            chunks.append(current)
            if chunk_overlap > 0:
                overlap_tail = current[-chunk_overlap:].lstrip()
                combined = (
                    f"{overlap_tail}{separator}{unit}" if overlap_tail else unit
                )
                current = combined if len(combined) <= chunk_size else unit
            else:
                current = unit

    if current:
        chunks.append(current)

    return chunks


def chunk_text(
    text: str,
    document_id: str,
    document_type: DocumentType,
    settings: Settings | None = None,
    chunk_size_chars: int | None = None,
    chunk_overlap_chars: int | None = None,
) -> list[TextChunk]:
    """Split text into section-aware chunks with deterministic IDs and safe metadata."""
    if not text or not text.strip():
        raise AppException(
            message="Cannot chunk empty document text.",
            status_code=status.HTTP_400_BAD_REQUEST,
            code="empty_input",
        )
    if not document_id or not document_id.strip():
        raise AppException(
            message="A valid document_id is required for chunking.",
            status_code=status.HTTP_400_BAD_REQUEST,
            code="invalid_document_id",
        )

    resolved_settings = settings or get_settings()
    max_size = (
        chunk_size_chars
        if chunk_size_chars is not None
        else resolved_settings.chunk_size_chars
    )
    overlap = (
        chunk_overlap_chars
        if chunk_overlap_chars is not None
        else resolved_settings.chunk_overlap_chars
    )

    if max_size <= 0 or overlap < 0 or overlap >= max_size:
        raise AppException(
            message="Invalid chunking configuration.",
            status_code=status.HTTP_400_BAD_REQUEST,
            code="invalid_chunk_config",
        )

    sections = _split_into_sections(text, document_type)
    result: list[TextChunk] = []
    chunk_index = 0

    for section_name, section_body in sections:
        paragraphs = [
            para.strip()
            for para in re.split(r"\n\s*\n", section_body)
            if para.strip()
        ]
        packed = _pack_units(paragraphs, "\n\n", max_size, overlap)
        for piece in packed:
            result.append(
                TextChunk(
                    chunk_id=build_chunk_id(document_type, document_id, chunk_index),
                    text=piece,
                    metadata=ChunkMetadata(
                        document_id=document_id,
                        document_type=document_type,
                        section=section_name,
                        chunk_index=chunk_index,
                    ),
                )
            )
            chunk_index += 1

    return result
