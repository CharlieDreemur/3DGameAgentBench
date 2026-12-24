"""Round-file discovery must cover every layout a collection ships.
"""

import pathlib

import pytest

from arena_authoring.services import authoring_batch


def _game(root, layout: str, rounds: int, *, context: bool = False) -> None:
    game = root / "G1"
    directory = game / "prompts" if layout == "prompts" else game
    directory.mkdir(parents=True)
    for position in range(1, rounds + 1):
        name = {
            "prompts": f"round-{position:02d}.md",
            "root_cN": f"c{position}_model_input.md",
            "root_roundN": f"round{position}_prompt.md",
        }[layout]
        (directory / name).write_text("build a game", encoding="utf-8")
    if context:
        (directory / "README.md").write_text("shared notes", encoding="utf-8")


def _scan(root):
    return authoring_batch.scan_source_root(str(root))[2]


class TestRoundLayouts:
    @pytest.mark.parametrize("layout", ["prompts", "root_cN", "root_roundN"])
    def test_each_layout_is_recognised(self, tmp_path, layout):
        _game(tmp_path, layout, 6)
        games = _scan(tmp_path)
        assert len(games) == 1
        assert games[0].round_count == 6

    def test_prompts_subdirectory_game_is_not_dropped(self, tmp_path):
        """The failure this guards is total, not per-game."""
        _game(tmp_path, "prompts", 7)
        assert authoring_batch.MIN_ROUNDS_PER_GAME <= 7 <= authoring_batch.MAX_ROUNDS_PER_GAME
        assert [game.game_key for game in _scan(tmp_path)] == ["G1"]

    def test_root_only_layout_still_works_without_prompts_dir(self, tmp_path):
        _game(tmp_path, "root_cN", 5)
        assert not (tmp_path / "G1" / "prompts").exists()
        assert _scan(tmp_path)[0].round_count == 5


class TestRoundCountBounds:
    @pytest.mark.parametrize("rounds", [1, 2, 3, 5, 9, 12])
    def test_accepted_range(self, tmp_path, rounds):
        _game(tmp_path, "prompts", rounds)
        assert _scan(tmp_path)[0].round_count == rounds

    def test_single_round_game_is_accepted(self, tmp_path):
        """A 1-round game is a legitimate benchmark case, not a scan error."""
        _game(tmp_path, "prompts", 1)
        assert _scan(tmp_path)[0].round_count == 1

    def test_zero_rounds_is_skipped_not_fatal(self, tmp_path):
        (tmp_path / "G1").mkdir()
        (tmp_path / "G1" / "assets").mkdir()
        with pytest.raises(authoring_batch.AuthoringBatchError) as error:
            _scan(tmp_path)
        assert error.value.code == "source_games_not_found"

    def test_over_max_rounds_is_rejected(self, tmp_path):
        _game(tmp_path, "prompts", authoring_batch.MAX_ROUNDS_PER_GAME + 1)
        with pytest.raises(authoring_batch.AuthoringBatchError) as error:
            _scan(tmp_path)
        assert error.value.code == "source_round_sequence_invalid"

    def test_gap_in_round_numbering_is_rejected(self, tmp_path):
        game = tmp_path / "G1" / "prompts"
        game.mkdir(parents=True)
        for name in ("round-01.md", "round-03.md"):
            (game / name).write_text("go", encoding="utf-8")
        with pytest.raises(authoring_batch.AuthoringBatchError) as error:
            _scan(tmp_path)
        assert error.value.code == "source_round_sequence_invalid"


class TestContextPath:
    def test_context_keeps_path_relative_to_game_root(self, tmp_path):
        """Freezing the bundle must copy the real file.

        A context document under ``prompts/`` recorded only as ``README.md``
        makes the freeze look for ``G1/README.md``, which does not exist, and
        the import dies with FileNotFoundError.
        """
        _game(tmp_path, "prompts", 2, context=True)
        games = _scan(tmp_path)
        assert [item.relative for item in games[0].context_files] == ["prompts/README.md"]

    def test_context_in_game_root_is_unchanged(self, tmp_path):
        """A game-root context file keeps its name — the rewrite is equivalent."""
        _game(tmp_path, "root_cN", 2, context=True)
        games = _scan(tmp_path)
        assert [item.relative for item in games[0].context_files] == ["README.md"]


class TestRecordedPathsResolve:
    """Every recorded relative path must exist under the game root.

    ``_freeze_bundle`` copies ``game.path / item.relative`` for every prompt
    and context file. A path recorded as a bare file name instead of its path
    relative to the game root makes the copy raise FileNotFoundError and the
    import dies before a single round runs — for a ``prompts/``-laid-out game
    the recorded name points at ``<game>/c1_model_input.md``, which is not
    there. Scanning looked fine; only freezing failed.
    """

    @pytest.mark.parametrize("layout", ["prompts", "root_cN", "root_roundN"])
    def test_round_and_context_files_exist_under_game_root(self, tmp_path, layout):
        _game(tmp_path, layout, 4, context=True)
        game = _scan(tmp_path)[0]
        for item in [*game.prompt_files, *game.context_files]:
            assert (game.path / pathlib.PurePosixPath(item.relative)).is_file(), (
                f"{layout}: recorded path {item.relative!r} does not exist under {game.path.name}"
            )

    def test_subdirectory_layout_records_the_subdirectory(self, tmp_path):
        _game(tmp_path, "prompts", 3, context=True)
        game = _scan(tmp_path)[0]
        assert [item.relative for item in game.prompt_files] == [
            "prompts/round-01.md", "prompts/round-02.md", "prompts/round-03.md",
        ]
        assert [item.relative for item in game.context_files] == ["prompts/README.md"]

    def test_root_layout_records_bare_names(self, tmp_path):
        _game(tmp_path, "root_cN", 2, context=True)
        game = _scan(tmp_path)[0]
        assert [item.relative for item in game.prompt_files] == [
            "c1_model_input.md", "c2_model_input.md",
        ]
        assert [item.relative for item in game.context_files] == ["README.md"]
