/* The same hand scores as cards.score7, written in C because the heads-up
   reads bot needs its equity against all 1326 opponent hands at every
   decision. equity.py builds this into a shared library on first use. */

#include <stdint.h>

static int straight_top(int mask) {
    /* bit 0 is the ace playing low, bit r + 1 is rank r */
    int ext = (mask << 1) | ((mask >> 12) & 1);
    for (int t = 13; t >= 4; t--) {
        int need = 0x1F << (t - 4);
        if ((ext & need) == need) return t - 1;
    }
    return -1;
}

static int64_t encode(int category, const int *kickers, int n) {
    int64_t score = category;
    for (int j = 0; j < 5; j++) {
        int k = 0;
        if (j < n && kickers[j] > 0) k = kickers[j];
        score = score * 13 + k;
    }
    return score;
}

/* the highest n ranks set in mask, written into out, returns how many */
static int top(int mask, int n, int *out) {
    int found = 0;
    for (int r = 12; r >= 0 && found < n; r--) {
        if (mask & (1 << r)) out[found++] = r;
    }
    return found;
}

/* best five of n cards, 5 <= n <= 7 */
static int64_t score_n(const int *cards, int n) {
    int counts[13] = {0};
    int suit_counts[4] = {0};
    int suit_masks[4] = {0};
    int present = 0;
    for (int i = 0; i < n; i++) {
        int r = cards[i] >> 2;
        int s = cards[i] & 3;
        counts[r]++;
        suit_counts[s]++;
        suit_masks[s] |= 1 << r;
        present |= 1 << r;
    }
    int flush_suit = 0;
    for (int s = 1; s < 4; s++) {
        if (suit_counts[s] > suit_counts[flush_suit]) flush_suit = s;
    }
    int has_flush = suit_counts[flush_suit] >= 5;
    int k[5];

    if (has_flush) {
        int sf = straight_top(suit_masks[flush_suit]);
        if (sf >= 0) {
            k[0] = sf;
            return encode(8, k, 1);
        }
    }
    int quads = 0, trips = 0, pairs = 0, singles = 0;
    for (int r = 0; r < 13; r++) {
        if (counts[r] == 4) quads |= 1 << r;
        if (counts[r] == 3) trips |= 1 << r;
        if (counts[r] == 2) pairs |= 1 << r;
        if (counts[r] == 1) singles |= 1 << r;
    }
    if (quads) {
        top(quads, 1, k);
        top(present & ~(1 << k[0]), 1, k + 1);
        return encode(7, k, 2);
    }
    int t[2];
    int p[3];
    int nt = top(trips, 2, t);
    int np = top(pairs, 3, p);
    if (nt >= 1 && (nt == 2 || np >= 1)) {
        k[0] = t[0];
        k[1] = -1;
        if (nt == 2) k[1] = t[1];
        if (np >= 1 && p[0] > k[1]) k[1] = p[0];
        return encode(6, k, 2);
    }
    if (has_flush) {
        top(suit_masks[flush_suit], 5, k);
        return encode(5, k, 5);
    }
    int st = straight_top(present);
    if (st >= 0) {
        k[0] = st;
        return encode(4, k, 1);
    }
    int s[5];
    top(singles, 5, s);
    if (nt == 1) {
        k[0] = t[0];
        k[1] = s[0];
        k[2] = s[1];
        return encode(3, k, 3);
    }
    if (np >= 2) {
        k[0] = p[0];
        k[1] = p[1];
        top(present & ~(1 << p[0]) & ~(1 << p[1]), 1, k + 2);
        return encode(2, k, 3);
    }
    if (np == 1) {
        k[0] = p[0];
        for (int j = 0; j < 3; j++) k[j + 1] = s[j];
        return encode(1, k, 4);
    }
    return encode(0, s, 5);
}

static int64_t score7(const int *cards) {
    return score_n(cards, 7);
}

void score_rows(const int *cards, int n, int64_t *out) {
    for (int i = 0; i < n; i++) out[i] = score7(cards + 7 * i);
}

void score_rows_n(const int *cards, int n, int width, int64_t *out) {
    for (int i = 0; i < n; i++) out[i] = score_n(cards + width * i, width);
}

/* Hero's showdown results against every hole-card pair (hi, lo with lo < hi,
   in that order), summed over the given runouts. Each runout holds `extra`
   cards that finish the board. Pairs that share a card with the hero, the
   board or the runout are skipped for it. wins counts a tie as half. */
void equity_vs_all(int h0, int h1, const int *board, int nb, const int *runouts,
                   int nrun, int extra, double *wins, double *counts) {
    int cards[7];
    for (int r = 0; r < nrun; r++) {
        int full[5];
        uint64_t dead = (1ULL << h0) | (1ULL << h1);
        for (int i = 0; i < nb; i++) {
            full[i] = board[i];
            dead |= 1ULL << board[i];
        }
        for (int i = 0; i < extra; i++) {
            full[nb + i] = runouts[r * extra + i];
            dead |= 1ULL << full[nb + i];
        }
        for (int i = 0; i < 5; i++) cards[2 + i] = full[i];
        cards[0] = h0;
        cards[1] = h1;
        int64_t mine = score7(cards);
        int index = 0;
        for (int hi = 1; hi < 52; hi++) {
            for (int lo = 0; lo < hi; lo++, index++) {
                if ((dead >> hi) & 1) continue;
                if ((dead >> lo) & 1) continue;
                cards[0] = hi;
                cards[1] = lo;
                int64_t theirs = score7(cards);
                counts[index] += 1.0;
                if (mine > theirs) wins[index] += 1.0;
                else if (mine == theirs) wins[index] += 0.5;
            }
        }
    }
}
