"""
Custom domain exceptions for the CiteBase application.
"""


class CiteBaseError(Exception):
    """Base exception for all CiteBase domain errors."""


class TenantNotFoundError(CiteBaseError):
    """Raised when a requested tenant account is missing or suspended."""


class CollectionNotFoundError(CiteBaseError):
    """Raised when an operation targets a non-existent document collection."""


class IngestionError(CiteBaseError):
    """Raised when document ingestion, parsing, or indexing fails."""
