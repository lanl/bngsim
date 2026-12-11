/*
 * DirectSelector.cpp
 *
 *  Created on: Jul 23, 2009
 *      Author: msneddon
 */



#include "reactionSelector.hh"

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#include <cmath>

using namespace std;
using namespace NFcore;

namespace {

unsigned int directSelectorTrailingZeroCount(std::uint64_t value)
{
#if defined(_MSC_VER)
	unsigned long bit = 0;
	_BitScanForward64(&bit, value);
	return static_cast<unsigned int>(bit);
#else
	return static_cast<unsigned int>(__builtin_ctzll(value));
#endif
}

/* The active bitset is maintained by every selector update.  A compact
 * EnergyPattern batch normally changes the values of already-active rules,
 * so rewriting the same word for every rule only creates avoidable stores.
 * The selector invariant guarantees that the bit reflects oldA on entry. */
inline void directSelectorUpdateActiveBit(
		std::uint64_t &word, std::uint64_t bit, bool wasActive, bool isActive)
{
	if (wasActive == isActive)
		return;
	if (isActive)
		word |= bit;
	else
		word &= ~bit;
}

}


double ReactionSelector::updateBatch(vector<ReactionClass *> &rxns)
{
	for (vector<ReactionClass *>::const_iterator it = rxns.begin();
			it != rxns.end(); ++it) {
		ReactionClass *r = *it;
		double oldA = r->get_a();
		double newA = r->update_a();
		update(r, oldA, newA);
	}
	return getAtot();
}

double ReactionSelector::updateCompactPartnerPoolBatch(
		const vector<ReactionClass *> &rxns,
		int oldPoolSize, int newPoolSize,
		unsigned long long deferredGeneration)
{
	if (oldPoolSize == newPoolSize)
		return getAtot();
	for (vector<ReactionClass *>::const_iterator it = rxns.begin();
			it != rxns.end(); ++it) {
		ReactionClass *r = *it;
		if (r == 0 || r->hasDeferredMembershipUpdate(deferredGeneration))
			continue;
		double oldA = r->get_a();
		double newA = r->update_a_for_compact_partner_pool(newPoolSize);
		update(r, oldA, newA);
	}
	return getAtot();
}


/* update() keeps Atot as a running sum, Atot - oldA + newA. Each update rounds
 * it twice, each time by at most about half an ulp of the largest value the sum
 * has held since it was last summed, so n updates leave it off by up to about
 * n * 2^-52 of that peak. A propensity added to a large total is rounded to the
 * total's spacing, and is not given back when the large term is taken off
 * again. A slow channel at 1e-6 beside a fast one at 1e11 was lost outright
 * once the fast one was 0, and beside one at 1e10 it came back as 1.907e-6
 * (bngsim GH #1666, RuleWorld/nfsim#123). The sum goes astray without a fall
 * too, where the roundings fall the same way every time: one molecule flipping
 * between two reactions beside a fixed background lost 2.2e-16 a cycle, and the
 * reaction listed last loses from every pick what the sum has lost.
 *
 * So Atot is summed afresh once it has fallen below 2^-10 of that peak, or
 * below 0, or once it has taken 2^12 updates since it was last summed, as
 * RuleMonkey sums its own every 4096 events. Where it is read, it has then
 * taken at most 2^12 updates more than one firing makes. With every rounding
 * the same way, the case that drifts, that leaves it off by at most about
 * 2^-40 of its peak. That is 2^-40 of a total near its peak, well below the
 * 2^-32 of the total to which a pick is drawn (NfsimRNG::random), and 2^-30 of
 * one that sits at 2^-10 of its peak. Where the roundings fall either way, it
 * is about 2^-46 and 2^-36.
 *
 * update() only counts and keeps the peak. The tests are made where the total
 * is read: before a waiting time is drawn from it (getAtotForDraw()) and before
 * a pick. Within a firing the total can dip and come back, as when a molecule
 * that carries nearly all of it leaves one reaction before it joins the next. A
 * sum is a pass over every reaction, where a pick stops at the one it draws, so
 * a test in update() would cost such a model a pass per firing. Where the total
 * is read, a sum comes once per 2^12 updates and once per fall by a factor of
 * 1024. Each is a pass over all N reactions, so a model whose total keeps
 * falling that far below its peak slows at least in proportion to N, and more
 * once the reactions no longer fit in cache. One A flipping at 1e6 and back at
 * 1e-3, so that nearly every other firing is such a fall, ran 1.7 to 1.8 times
 * as long beside 1000 births at 1e-9 as without the tests, and 17 to 28 times
 * as long beside 10,000, on two machines. The count alone costs a pass per
 * 4096 updates.
 *
 * RuleWorld/nfsim#128, merged upstream as 7501f675, makes the same test of the
 * fall, before a waiting time is drawn, and has no count.
 *
 * The sum reads the propensities the running sum is made of, the ones a pick
 * reads (each reaction's get_a(), or the selector's own copy of it on the
 * sparse path), rather than computing every rate again as
 * refactorPropensities() does.
 *
 * A total that is not finite is never summed afresh here: it is the model's
 * own, and the host reports it. */
static const double ATOT_RESUM_FRACTION = 1.0 / 1024.0;   // 2^-10
static const unsigned int ATOT_RESUM_UPDATES = 4096;      // 2^12


DirectSelector::DirectSelector(vector <ReactionClass *> &rxns, System *sys) :
	ReactionSelector(sys)
{
	this->Atot = 0;
	this->n_reactions = rxns.size();
	this->reactionIndexMode = -1;
	this->reactionClassList = new ReactionClass *[n_reactions];
	this->selectionBlockSize = 16;
	this->selectionBlockPropensities.assign(
			(static_cast<std::size_t>(n_reactions) + selectionBlockSize - 1) /
					selectionBlockSize, 0.0);
	this->reactionPropensities.assign(static_cast<std::size_t>(n_reactions), 0.0);
	this->sparseSelectionSafe = n_reactions > 0;
	for(int r=0; r<n_reactions; r++) {
		reactionClassList[r] = rxns.at(r);
		double propensity = reactionClassList[r]->get_a();
		reactionPropensities[static_cast<std::size_t>(r)] = propensity;
		Atot += propensity;
		selectionBlockPropensities[static_cast<std::size_t>(r) /
				selectionBlockSize] += propensity;
		if (!reactionClassList[r]->supportsSparseSelection())
			sparseSelectionSafe = false;
	}
	if (sparseSelectionSafe) {
		activeReactionBits.assign(
				(static_cast<std::size_t>(n_reactions) + 63) / 64, 0);
		for (int r=0; r<n_reactions; r++) {
			if (reactionPropensities[static_cast<std::size_t>(r)] != 0.0)
				activeReactionBits[static_cast<std::size_t>(r) >> 6] |=
					(std::uint64_t(1) << (r & 63));
		}
	} else {
		vector<double>().swap(reactionPropensities);
	}
	compactPoolGroupByReaction.assign(static_cast<std::size_t>(n_reactions), -1);
	compactPoolCoefficients.assign(static_cast<std::size_t>(n_reactions), 0.0);
	if (sparseSelectionSafe) {
		for (int r = 0; r < n_reactions; ++r) {
			ReactionClass *reaction = reactionClassList[r];
			if (!reaction->supportsCompactPartnerPoolScale()) continue;
			CompactPartnerPool *pool = reaction->getCompactPartnerPool();
			if (pool == 0 || !pool->supportsBatchUpdate()) continue;
			bool everyRegisteredReactionSupportsScale = true;
			const vector<ReactionClass *> &registered =
					pool->getRegisteredReactions();
			for (vector<ReactionClass *>::const_iterator it = registered.begin();
					it != registered.end(); ++it) {
				if (*it == 0 || !(*it)->supportsCompactPartnerPoolScale()) {
					everyRegisteredReactionSupportsScale = false;
					break;
				}
			}
			if (!everyRegisteredReactionSupportsScale) continue;
			int groupIndex = findCompactPoolGroup(pool);
			if (groupIndex < 0) {
				CompactPoolSelectionGroup group;
				group.pool = pool;
				group.poolSize = pool->size();
				group.blockCoefficients.assign(
						selectionBlockPropensities.size(), 0.0);
				compactPoolSelectionGroups.push_back(group);
				groupIndex = static_cast<int>(compactPoolSelectionGroups.size() - 1);
			}
			compactPoolGroupByReaction[static_cast<std::size_t>(r)] = groupIndex;
			compactPoolSelectionGroups[groupIndex].reactionIndices.push_back(r);
		}
	}
	markSummed();
}



DirectSelector::~DirectSelector()
{
	Atot = 0;
	n_reactions = 0;
	delete [] reactionClassList;
	sparseSelectionSafe = false;
	activeReactionBits.clear();
	reactionPropensities.clear();
	compactPoolGroupByReaction.clear();
	compactPoolCoefficients.clear();
	compactPoolSelectionGroups.clear();
}

int DirectSelector::findCompactPoolGroup(CompactPartnerPool *pool) const
{
	if (pool == 0) return -1;
	for (std::size_t i = 0; i < compactPoolSelectionGroups.size(); ++i) {
		if (compactPoolSelectionGroups[i].pool == pool)
			return static_cast<int>(i);
	}
	return -1;
}

void DirectSelector::updateCompactPoolActiveBits(
		const CompactPoolSelectionGroup &group, bool active)
{
	if (!sparseSelectionSafe) return;
	for (vector<int>::const_iterator it = group.reactionIndices.begin();
			it != group.reactionIndices.end(); ++it) {
		int reaction = *it;
		bool isActive = active &&
				compactPoolCoefficients[static_cast<std::size_t>(reaction)] != 0.0;
		std::uint64_t &word =
				activeReactionBits[static_cast<std::size_t>(reaction) >> 6];
		std::uint64_t bit = std::uint64_t(1) << (reaction & 63);
		if (isActive)
			word |= bit;
		else
			word &= ~bit;
	}
}

void DirectSelector::applyCompactPoolGroupSize(
		int groupIndex, int newPoolSize)
{
	CompactPoolSelectionGroup &group =
			compactPoolSelectionGroups[static_cast<std::size_t>(groupIndex)];
	if (group.poolSize == newPoolSize) return;
	double delta = static_cast<double>(newPoolSize - group.poolSize);
	Atot += group.totalCoefficient * delta;
	noteUpdate();
	for (std::size_t block = 0; block < group.blockCoefficients.size(); ++block)
		selectionBlockPropensities[block] +=
				group.blockCoefficients[block] * delta;
	bool crossedZero = (group.poolSize == 0) != (newPoolSize == 0);
	group.poolSize = newPoolSize;
	if (crossedZero)
		updateCompactPoolActiveBits(group, newPoolSize != 0);
}

void DirectSelector::synchronizeCompactPoolGroup(int groupIndex)
{
	CompactPoolSelectionGroup &group =
			compactPoolSelectionGroups[static_cast<std::size_t>(groupIndex)];
	if (group.pool != 0)
		applyCompactPoolGroupSize(groupIndex, group.pool->size());
}

double DirectSelector::getSelectionPropensity(std::size_t reaction) const
{
	if (reaction < compactPoolGroupByReaction.size()) {
		int groupIndex = compactPoolGroupByReaction[reaction];
		if (groupIndex >= 0)
			return compactPoolCoefficients[reaction] *
					static_cast<double>(compactPoolSelectionGroups[
							static_cast<std::size_t>(groupIndex)].poolSize);
	}
	return reactionPropensities[reaction];
}

double DirectSelector::refactorPropensities()
{
	Atot = 0;
	std::fill(selectionBlockPropensities.begin(),
			selectionBlockPropensities.end(), 0.0);
	if (sparseSelectionSafe)
		std::fill(activeReactionBits.begin(), activeReactionBits.end(), 0);
	for (vector<CompactPoolSelectionGroup>::iterator it =
			compactPoolSelectionGroups.begin();
			it != compactPoolSelectionGroups.end(); ++it) {
		it->poolSize = it->pool == 0 ? 0 : it->pool->size();
		it->totalCoefficient = 0.0;
		std::fill(it->blockCoefficients.begin(),
				it->blockCoefficients.end(), 0.0);
	}
	for(int r=0; r<n_reactions; r++) {
		double propensity = reactionClassList[r]->update_a();
		if (sparseSelectionSafe) {
			reactionPropensities[static_cast<std::size_t>(r)] = propensity;
			int groupIndex = compactPoolGroupByReaction[
					static_cast<std::size_t>(r)];
			if (groupIndex >= 0) {
				double coefficient = reactionClassList[r]->
						getCompactPartnerPoolCoefficient();
				compactPoolCoefficients[static_cast<std::size_t>(r)] = coefficient;
				CompactPoolSelectionGroup &group = compactPoolSelectionGroups[
						static_cast<std::size_t>(groupIndex)];
				group.totalCoefficient += coefficient;
				group.blockCoefficients[static_cast<std::size_t>(r) /
						selectionBlockSize] += coefficient;
			}
		}
		Atot += propensity;
		selectionBlockPropensities[static_cast<std::size_t>(r) /
				selectionBlockSize] += propensity;
		if (sparseSelectionSafe && propensity != 0.0)
			activeReactionBits[static_cast<std::size_t>(r) >> 6] |=
				(std::uint64_t(1) << (r & 63));
	}
	markSummed();
	return Atot;
}


void DirectSelector::resumPropensities()
{
	/* The sums a pick reads: Atot, and each block's, which the block scan
	 * walks and which drift the same way. A pick reads the selector's own
	 * copy of each propensity on the sparse path and get_a() on the dense
	 * one, so the sum reads the same. */
	Atot = 0;
	std::fill(selectionBlockPropensities.begin(),
			selectionBlockPropensities.end(), 0.0);
	for(int r=0; r<n_reactions; r++) {
		double propensity = sparseSelectionSafe
				? getSelectionPropensity(static_cast<std::size_t>(r))
				: reactionClassList[r]->get_a();
		Atot += propensity;
		selectionBlockPropensities[static_cast<std::size_t>(r) /
				selectionBlockSize] += propensity;
	}
	markSummed();
}


void DirectSelector::noteUpdate()
{
	++updatesSinceSum;
	if(Atot > AtotPeak) {
		AtotPeak = Atot;
		AtotResumBelow = AtotPeak * ATOT_RESUM_FRACTION;
	}
}


void DirectSelector::markSummed()
{
	AtotPeak = Atot > 0 ? Atot : 0;
	AtotResumBelow = AtotPeak * ATOT_RESUM_FRACTION;
	updatesSinceSum = 0;
}


void DirectSelector::resumIfStale()
{
	if(!std::isfinite(Atot)) return;
	if(Atot < AtotResumBelow || updatesSinceSum >= ATOT_RESUM_UPDATES) resumPropensities();
}


double DirectSelector::getAtotForDraw()
{
	resumIfStale();
	return Atot;
}


double DirectSelector::update(ReactionClass *r,double oldA, double newA)
{
	if (reactionIndexMode < 0) {
		reactionIndexMode = 1;
		for (int i = 0; i < n_reactions; ++i) {
			if (reactionClassList[i]->getRxnId() != i) {
				reactionIndexMode = 0;
				break;
			}
		}
	}
	int reaction = r->getRxnId();
	if (reactionIndexMode == 0 && (reaction < 0 || reaction >= n_reactions ||
			reactionClassList[reaction] != r)) {
		/* System::prepareForSimulation() assigns the global reaction id
		 * before any runtime update.  Retain a cold fallback for callers
		 * that construct a selector directly in tests. */
		for (reaction = 0; reaction < n_reactions; ++reaction) {
			if (reactionClassList[reaction] == r) break;
		}
	}
	if (reaction >= 0 && reaction < n_reactions) {
		std::size_t reactionIndex = static_cast<std::size_t>(reaction);
		int groupIndex = reactionIndex < compactPoolGroupByReaction.size()
				? compactPoolGroupByReaction[reactionIndex] : -1;
		if (groupIndex >= 0) {
			synchronizeCompactPoolGroup(groupIndex);
			CompactPoolSelectionGroup &group = compactPoolSelectionGroups[
					static_cast<std::size_t>(groupIndex)];
			double oldEffective = compactPoolCoefficients[reactionIndex] *
					static_cast<double>(group.poolSize);
			double oldCoefficient = compactPoolCoefficients[reactionIndex];
			double newCoefficient = r->getCompactPartnerPoolCoefficient();
			Atot -= oldEffective;
			Atot += newA;
			std::size_t block = reactionIndex / selectionBlockSize;
			selectionBlockPropensities[block] -= oldEffective;
			selectionBlockPropensities[block] += newA;
			group.totalCoefficient += newCoefficient - oldCoefficient;
			group.blockCoefficients[block] += newCoefficient - oldCoefficient;
			compactPoolCoefficients[reactionIndex] = newCoefficient;
			if (sparseSelectionSafe) {
				reactionPropensities[reactionIndex] = newA;
				std::uint64_t &word = activeReactionBits[reactionIndex >> 6];
				std::uint64_t bit = std::uint64_t(1) << (reaction & 63);
				directSelectorUpdateActiveBit(word, bit,
						oldEffective != 0.0, newA != 0.0);
			}
			noteUpdate();
			return Atot;
		}
	}
	Atot-=oldA;
	Atot+=newA;
	noteUpdate();
	if (reaction >= 0 && reaction < n_reactions) {
		std::size_t block = static_cast<std::size_t>(reaction) /
				selectionBlockSize;
		selectionBlockPropensities[block] -= oldA;
		selectionBlockPropensities[block] += newA;
		if (sparseSelectionSafe)
			reactionPropensities[static_cast<std::size_t>(reaction)] = newA;
	}
	if (sparseSelectionSafe) {
		if (reaction < n_reactions) {
			std::uint64_t &word =
				activeReactionBits[static_cast<std::size_t>(reaction) >> 6];
			std::uint64_t bit = std::uint64_t(1) << (reaction & 63);
			directSelectorUpdateActiveBit(word, bit,
				oldA != 0.0, newA != 0.0);
		}
	}
	return Atot;
}

double DirectSelector::updateBatch(vector<ReactionClass *> &rxns)
{
	if (reactionIndexMode < 0) {
		reactionIndexMode = 1;
		for (int i = 0; i < n_reactions; ++i) {
			if (reactionClassList[i]->getRxnId() != i) {
				reactionIndexMode = 0;
				break;
			}
		}
	}
	for (vector<ReactionClass *>::const_iterator it = rxns.begin();
			it != rxns.end(); ++it) {
		ReactionClass *r = *it;
		int reaction = r->getRxnId();
		if (reactionIndexMode == 0 && (reaction < 0 || reaction >= n_reactions ||
				reactionClassList[reaction] != r)) {
			/* System::prepareForSimulation() assigns the global reaction id
			 * before any runtime update.  Retain a cold fallback for callers
			 * that construct a selector directly in tests. */
			for (reaction = 0; reaction < n_reactions; ++reaction) {
				if (reactionClassList[reaction] == r) break;
			}
		}
		bool indexedReaction = sparseSelectionSafe &&
			reaction >= 0 && reaction < n_reactions &&
			reactionClassList[reaction] == r;
		int groupIndex = indexedReaction &&
				static_cast<std::size_t>(reaction) <
						compactPoolGroupByReaction.size()
			? compactPoolGroupByReaction[static_cast<std::size_t>(reaction)] : -1;
		if (groupIndex >= 0) {
			synchronizeCompactPoolGroup(groupIndex);
			CompactPoolSelectionGroup &group = compactPoolSelectionGroups[
					static_cast<std::size_t>(groupIndex)];
			std::size_t reactionIndex = static_cast<std::size_t>(reaction);
			double oldA = compactPoolCoefficients[reactionIndex] *
					static_cast<double>(group.poolSize);
			double newA = r->update_a();
			double oldCoefficient = compactPoolCoefficients[reactionIndex];
			double newCoefficient = r->getCompactPartnerPoolCoefficient();
			Atot -= oldA;
			Atot += newA;
			std::size_t block = reactionIndex / selectionBlockSize;
			selectionBlockPropensities[block] -= oldA;
			selectionBlockPropensities[block] += newA;
			group.totalCoefficient += newCoefficient - oldCoefficient;
			group.blockCoefficients[block] += newCoefficient - oldCoefficient;
			compactPoolCoefficients[reactionIndex] = newCoefficient;
			reactionPropensities[reactionIndex] = newA;
			std::uint64_t &word = activeReactionBits[reactionIndex >> 6];
			std::uint64_t bit = std::uint64_t(1) << (reaction & 63);
			directSelectorUpdateActiveBit(word, bit,
					oldA != 0.0, newA != 0.0);
			noteUpdate();
			continue;
		}
		double oldA = indexedReaction
				? reactionPropensities[static_cast<std::size_t>(reaction)]
				: r->get_a();
		double newA = r->update_a();
		Atot -= oldA;
		Atot += newA;
		noteUpdate();
		if (reaction < 0 || reaction >= n_reactions) continue;
		std::size_t block = static_cast<std::size_t>(reaction) /
				selectionBlockSize;
		selectionBlockPropensities[block] -= oldA;
		selectionBlockPropensities[block] += newA;
		if (sparseSelectionSafe)
			reactionPropensities[static_cast<std::size_t>(reaction)] = newA;
		if (sparseSelectionSafe) {
			std::uint64_t &word =
				activeReactionBits[static_cast<std::size_t>(reaction) >> 6];
			std::uint64_t bit =
				std::uint64_t(1) << (reaction & 63);
			directSelectorUpdateActiveBit(word, bit,
					oldA != 0.0, newA != 0.0);
		}
	}
	return Atot;
}

double DirectSelector::updateCompactPartnerPoolBatch(
		const vector<ReactionClass *> &rxns,
		int oldPoolSize, int newPoolSize,
		unsigned long long deferredGeneration)
{
	if (oldPoolSize == newPoolSize)
		return Atot;
	int groupIndex = findCompactPoolGroup(
			rxns.empty() ? 0 : rxns.front()->getCompactPartnerPool());
	if (groupIndex >= 0) {
		/* The lazy scale is exact for every factorized reaction in this group.
		 * Weighted-side changes are handled by updateBatch(), which synchronizes
		 * the group first when the same deferred batch touches both endpoints. */
		(void)deferredGeneration;
		applyCompactPoolGroupSize(groupIndex, newPoolSize);
		return Atot;
	}
	if (reactionIndexMode < 0) {
		reactionIndexMode = 1;
		for (int i = 0; i < n_reactions; ++i) {
			if (reactionClassList[i]->getRxnId() != i) {
				reactionIndexMode = 0;
				break;
			}
		}
	}
	for (vector<ReactionClass *>::const_iterator it = rxns.begin();
			it != rxns.end(); ++it) {
		ReactionClass *r = *it;
		if (r == 0 || r->hasDeferredMembershipUpdate(deferredGeneration))
			continue;
		int reaction = r->getRxnId();
		if (reaction < 0 || reaction >= n_reactions ||
				reactionClassList[reaction] != r) {
			for (reaction = 0; reaction < n_reactions; ++reaction) {
				if (reactionClassList[reaction] == r) break;
			}
		}
		if (reaction < 0 || reaction >= n_reactions) {
			double oldA = r->get_a();
			double newA = r->update_a_for_compact_partner_pool(newPoolSize);
			update(r, oldA, newA);
			continue;
		}

		std::size_t reactionIndex = static_cast<std::size_t>(reaction);
		double oldA = sparseSelectionSafe
				? reactionPropensities[reactionIndex] : r->get_a();
		double newA = r->update_a_for_compact_partner_pool(newPoolSize);
		Atot -= oldA;
		Atot += newA;
		noteUpdate();
		std::size_t block = reactionIndex / selectionBlockSize;
		/* Keep the same per-rule floating-point update order as updateBatch().
		 * The grouped path removes selector dispatch and generic propensity
		 * work, but must not perturb the block sums that drive selection. */
		selectionBlockPropensities[block] -= oldA;
		selectionBlockPropensities[block] += newA;
		if (sparseSelectionSafe) {
			reactionPropensities[reactionIndex] = newA;
			std::uint64_t &word = activeReactionBits[reactionIndex >> 6];
			std::uint64_t bit = std::uint64_t(1) << (reaction & 63);
			directSelectorUpdateActiveBit(word, bit,
					oldA != 0.0, newA != 0.0);
		}
	}
	return Atot;
}



double DirectSelector::getNextReactionClass(ReactionClass *&rc)
{
	resumIfStale();
	// Nothing fires at a total of 0, or one that is not a number. random(0) is
	// 0, which the first reaction would pass below with a propensity of 0; a
	// pick that passed every reaction sums them afresh and comes back here.
	if(!(Atot > 0)) {
		rc = 0;
		return 0;
	}
	double randNum = sys_->getRNG().random(Atot);

	double a_sum=0, last_a_sum=0;
	/* Compact EnergyPattern reactions are safe for an order-preserving sparse
	 * scan.  Use bounded prefix blocks for that path; retain the legacy dense
	 * scan for reaction classes whose zero-rate membership cannot be indexed. */
	if (sparseSelectionSafe && selectionBlockPropensities.size() > 1) {
		for (std::size_t block = 0;
				block < selectionBlockPropensities.size(); ++block) {
			double blockPropensity = selectionBlockPropensities[block];
			if (randNum <= a_sum + blockPropensity) {
				std::size_t first = block * selectionBlockSize;
				std::size_t last = std::min<std::size_t>(
						first + selectionBlockSize,
						static_cast<std::size_t>(n_reactions));
				/* Enumerate only active rules in the selected block.  The normal
				 * compact selector uses 16-rule blocks, so a block fits in one
				 * active-bit word and ctz preserves the legacy reaction order while
				 * avoiding a branch for every inactive rule. */
				if (sparseSelectionSafe && selectionBlockSize <= 64 &&
						(first >> 6) == ((last - 1) >> 6)) {
					unsigned int bitOffset =
						static_cast<unsigned int>(first & 63);
					std::uint64_t active = activeReactionBits[first >> 6] >> bitOffset;
					unsigned int bitCount =
						static_cast<unsigned int>(last - first);
					if (bitCount < 64)
						active &= (std::uint64_t(1) << bitCount) - 1;
					while (active != 0) {
						unsigned int bit = directSelectorTrailingZeroCount(active);
						std::size_t r = first + bit;
						active &= active - 1;
						a_sum += getSelectionPropensity(r);
						if (randNum <= a_sum) {
							rc = reactionClassList[r];
							return (randNum-last_a_sum);
						}
						last_a_sum = a_sum;
					}
				} else {
					for (std::size_t r = first; r < last; ++r) {
						if (sparseSelectionSafe &&
								(activeReactionBits[r >> 6] &
										(std::uint64_t(1) << (r & 63))) == 0)
							continue;
						a_sum += getSelectionPropensity(r);
						if (randNum <= a_sum) {
							rc = reactionClassList[r];
							return (randNum-last_a_sum);
						}
						last_a_sum = a_sum;
					}
				}
				/* A block sum can differ from the scalar prefix by one ulp
				 * after many incremental updates.  Continue from the exact
				 * scanned prefix if that rare boundary case occurs. */
				last_a_sum = a_sum;
				continue;
			}
			a_sum += blockPropensity;
			last_a_sum = a_sum;
		}
		this->refactorPropensities();
		return getNextReactionClass(rc);
	}

	//WARNING - DO NOT USE THE DEFAULT C++ RANDOM NUMBER GENERATOR FOR THIS STEP
	// - IT INTRODUCES SMALL NUMERICAL ERRORS CAUSING THE ORDER OF RXNS TO
	//   AFFECT SIMULATION RESULTS
	if (sparseSelectionSafe) {
		for(std::size_t wordIndex=0; wordIndex<activeReactionBits.size();
				++wordIndex) {
			std::uint64_t active = activeReactionBits[wordIndex];
			while (active != 0) {
				unsigned int bit = directSelectorTrailingZeroCount(active);
				unsigned int r = static_cast<unsigned int>((wordIndex << 6) + bit);
				active &= active - 1;
				a_sum += getSelectionPropensity(r);
				if(randNum <= a_sum)
				{
					rc = reactionClassList[r];
					return (randNum-last_a_sum);
				}
				last_a_sum = a_sum;
			}
		}
	} else {
		for(int r=0; r<n_reactions; r++) {
			a_sum += reactionClassList[r]->get_a();
			if(randNum <= a_sum)
			{
				rc = reactionClassList[r];
				return (randNum-last_a_sum);
			}
			last_a_sum = a_sum;
		}
	}

	this->refactorPropensities();
	return getNextReactionClass(rc);

}


double DirectSelector::getAtot()
{
	return Atot;
}
