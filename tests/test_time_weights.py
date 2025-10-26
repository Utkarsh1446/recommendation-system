"""
Test time-of-day rhythm and weight calculations.
"""
import pytest
from datetime import datetime
from src.services.time_weights import (
    get_time_slot,
    get_time_weights,
    calculate_time_match_score,
)


def test_time_slot_mapping():
    """Test that hours map to correct time slots."""
    assert get_time_slot(7) == "6-8"
    assert get_time_slot(9) == "8-10"
    assert get_time_slot(11) == "10-12"
    assert get_time_slot(13) == "12-14"
    assert get_time_slot(15) == "14-16"
    assert get_time_slot(17) == "16-18"
    assert get_time_slot(19) == "18-20"
    assert get_time_slot(21) == "20-22"
    assert get_time_slot(23) == "22-24"
    assert get_time_slot(1) == "0-3"
    assert get_time_slot(4) == "3-5"
    assert get_time_slot(5) == "5-6"


def test_boundary_hours():
    """Test boundary conditions for time slots."""
    assert get_time_slot(6) == "6-8"
    assert get_time_slot(8) == "8-10"
    assert get_time_slot(0) == "0-3"
    assert get_time_slot(12) == "12-14"


def test_time_weights_structure():
    """Test that time weights return expected structure."""
    now = datetime(2024, 1, 1, 9, 0)  # 9 AM
    weights = get_time_weights(now)

    assert "slot" in weights
    assert "preferred_tones" in weights
    assert "preferred_categories" in weights
    assert "preferred_emotions" in weights
    assert "preferred_energy" in weights

    assert weights["slot"] == "8-10"


def test_morning_weights():
    """Test morning time (8-10 AM) prefers focus/learning."""
    now = datetime(2024, 1, 1, 9, 0)
    weights = get_time_weights(now)

    assert "learning" in weights["preferred_categories"] or "strategy" in weights["preferred_categories"]
    assert weights["preferred_energy"] == "high"


def test_afternoon_dip_weights():
    """Test afternoon dip (2-4 PM) prefers emotional/relatable."""
    now = datetime(2024, 1, 1, 15, 0)
    weights = get_time_weights(now)

    assert "emotional" in weights["preferred_categories"] or "relationships" in weights["preferred_categories"]
    assert weights["preferred_energy"] == "low"


def test_late_night_weights():
    """Test late night (10 PM - 12 AM) prefers philosophical/deep."""
    now = datetime(2024, 1, 1, 23, 0)
    weights = get_time_weights(now)

    assert "philosophy" in weights["preferred_categories"] or "deep_thoughts" in weights["preferred_categories"]
    assert weights["preferred_energy"] == "low"


def test_time_match_score_perfect():
    """Test perfect time match gives high score."""
    score = calculate_time_match_score(
        content_tone="driven",
        content_category="learning",
        content_energy="high",
        ideal_time_slot="8-10",
        current_slot="8-10",
    )

    assert score >= 0.7  # Should get slot match + category + energy


def test_time_match_score_mismatch():
    """Test mismatched time gives lower score."""
    score = calculate_time_match_score(
        content_tone="reflective",
        content_category="philosophy",
        content_energy="low",
        ideal_time_slot="22-24",
        current_slot="8-10",
    )

    assert score < 0.5  # No slot match, wrong energy/category for morning
