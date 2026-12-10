# Main results in two commands: `make data` then `make exp1`.
MAIN = PS-2009-07-01_2009-07-23_25NLH
REPLICATIONS = PTY-2009-07-01_2009-07-23_25NLH ONG-2009-07-01_2009-07-23_400NLH

.PHONY: test data data-all exp1 replications ids sim notebook replay solver blueprint exp3 showdowns ranges exp4

test:
	uv run pytest -q

# the PokerStars 25NL folder only (0.8 GB of the zip, about 10 minutes); data-all gets all 27
data:
	uv run pokermodel download --only $(MAIN)
	uv run pokermodel build --only $(MAIN)

data-all:
	uv run pokermodel download
	uv run pokermodel build

exp1:
	uv run pokermodel exp1 --only $(MAIN) --name ps25
	uv run jupyter nbconvert --to notebook --execute --inplace notebooks/experiment1.ipynb

replications:
	uv run pokermodel download --only $(REPLICATIONS)
	uv run pokermodel build --only $(REPLICATIONS)
	uv run pokermodel exp1 --only PTY-2009-07-01_2009-07-23_25NLH --name pty25 --max-train 1000000
	uv run pokermodel exp1 --only ONG-2009-07-01_2009-07-23_400NLH --name ong400 --max-train 1000000

ids:
	uv run pokermodel ids

sim:
	uv run pokermodel sim --build-pool

# Experiment 3 (heads-up): fetch and build the solver, train the blueprint
# (6 to 8 hours), then the matches. The clone model needs data-all.
solver:
	scripts/get_solver.sh

blueprint: solver
	scripts/build_blueprint.sh

# the main run, then the follow-up with reads kept within the blueprint's support
exp3:
	uv run pokermodel exp3 --fit
	uv run pokermodel exp3 --name hu100_safe --safe --seed 1 --lbr-matches 0

# heads-up hands with shown cards, for learning ranges (needs data-all; iPoker is skipped, it never records them)
showdowns:
	uv run pokermodel showdowns

# range models for each half of the players (about 25 minutes each), then the check on the other half
ranges: showdowns
	uv run pokermodel ranges --side a
	uv run pokermodel ranges --side b
	uv run pokermodel ranges --check --hands 40000

# Experiment 4: GTO vs GTO plus a range read (needs blueprint, exp3 and ranges; about 4 hours)
exp4:
	uv run pokermodel exp4

notebook:
	uv run jupyter nbconvert --to notebook --execute --inplace notebooks/experiment1.ipynb

# writes only under data/pokernow/replay (gitignored)
replay:
	uv run pokermodel replay
