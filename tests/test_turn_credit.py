import torch

from selfplay.turn_credit import advantages


def rows():
    # Two games, both seats, interleaved as the collectors return them.
    game = torch.tensor([0, 0, 1, 0, 0, 1, 0])
    side = torch.tensor([0, 1, 0, 0, 1, 0, 0])
    value = torch.tensor([0.1, -0.2, 0.0, 0.5, -0.4, 0.3, 0.8])
    target = torch.tensor([1.0, -1.0, -1.0, 1.0, -1.0, -1.0, 1.0])
    return dict(game=game, side=side, value=value, target=target)


def test_lambda_one_is_result_minus_value():
    r = rows()
    torch.testing.assert_close(advantages(r, 1.0), r["target"] - r["value"])


def test_lambda_zero_is_the_change_to_the_same_players_next_decision():
    expected = torch.tensor([0.4, -0.2, 0.3, 0.3, -0.6, -1.3, 0.2])
    torch.testing.assert_close(advantages(rows(), 0.0), expected)


def test_lambda_between_discounts_later_changes():
    # Game 0, seat 0: changes 0.4, 0.3, 0.2.
    assert abs(float(advantages(rows(), 0.5)[0]) - (0.4 + 0.15 + 0.05)) < 1e-6
