// Prints the trainer's on-the-fly river bucket for each hand index on stdin.
// tests compare them with the bucket file that blueprint.py reads.
#include <stdio.h>
#include <memory>

#include "board_tree.h"
#include "buckets.h"
#include "card_abstraction.h"
#include "card_abstraction_params.h"
#include "files.h"
#include "game.h"
#include "game_params.h"
#include "hand_value_tree.h"
#include "params.h"

int main(int argc, char *argv[]) {
  if (argc != 3) {
    fprintf(stderr, "USAGE: %s <game params> <card params>\n", argv[0]);
    return 1;
  }
  Files::Init();
  std::unique_ptr<Params> game_params = CreateGameParams();
  game_params->ReadFromFile(argv[1]);
  Game::Initialize(*game_params);
  std::unique_ptr<Params> card_params = CreateCardAbstractionParams();
  card_params->ReadFromFile(argv[2]);
  CardAbstraction card_abstraction(*card_params);
  BoardTree::Create();
  HandValueTree::Create();
  Buckets buckets(card_abstraction, true);
  unsigned int h;
  while (scanf("%u", &h) == 1) printf("%i\n", buckets.Bucket(Game::MaxStreet(), h));
  return 0;
}
