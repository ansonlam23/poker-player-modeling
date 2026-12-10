// Prints the solver's board index and hole-card-pair index for each deal on
// stdin, one per line: "<street> <hole hole> <board cards...>" as card numbers.
// tests/test_headsup.py compares these with blueprint.py's own canonical form.
#include <stdio.h>
#include <memory>

#include "board_tree.h"
#include "canonical.h"
#include "cards.h"
#include "files.h"
#include "game.h"
#include "game_params.h"
#include "hand_tree.h"
#include "params.h"

int main(int argc, char *argv[]) {
  if (argc != 2) {
    fprintf(stderr, "USAGE: %s <game params>\n", argv[0]);
    return 1;
  }
  Files::Init();
  std::unique_ptr<Params> game_params = CreateGameParams();
  game_params->ReadFromFile(argv[1]);
  Game::Initialize(*game_params);
  BoardTree::Create();
  BoardTree::CreateLookup();
  int st;
  while (scanf("%i", &st) == 1) {
    Card raw_hole[2], raw_board[5], canon_hole[2], canon_board[5];
    scanf("%i %i", &raw_hole[0], &raw_hole[1]);
    int n = Game::NumBoardCards(st);
    for (int i = 0; i < n; ++i) scanf("%i", &raw_board[i]);
    CanonicalizeCards(raw_board, raw_hole, st, canon_board, canon_hole);
    int bd = BoardTree::LookupBoard(canon_board, st);
    Card cards[7];
    cards[0] = canon_hole[0];
    cards[1] = canon_hole[1];
    for (int i = 0; i < n; ++i) cards[2 + i] = canon_board[i];
    printf("%i %i\n", bd, HCPIndex(st, cards));
  }
  return 0;
}
