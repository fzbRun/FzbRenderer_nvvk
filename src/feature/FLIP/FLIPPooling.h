#pragma once

// Host-side FLIP pooling, shared by the FLIP feature (in-engine per-frame stats) and the offline
// runner (calibration / cross-checks). The algorithms are copied from the official NVlabs/flip
// implementation:
//   * mean / min / max : plain pixel statistics (tool/pooling.h update()).
//   * wmedian / q25 / q75 : the exact data-based weighted percentile the official tool prints
//     (FLIPToolHelpers.h L342-344 -> pooling.h getPercentile(percent, bWeighted = true)).
//   * *_hist : the histogram-interpolated variant (pooling.h getWeightedPercentile), kept for
//     cross-checking against the audit document's section 3.1.
// Keeping this header shared means the engine and flip_offline.exe cannot drift apart.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace FzbRenderer {

struct FLIPStats
{
	double      mean = 0.0;
	double      minValue = 1.0e30;
	double      maxValue = -1.0e30;
	double      wmedian = 0.0;
	double      q25 = 0.0;
	double      q75 = 0.0;
	double      wmedianHist = 0.0;
	double      q25Hist = 0.0;
	double      q75Hist = 0.0;
	std::size_t outOfRange = 0;
};

inline double flipWeightedPercentileExact(const std::vector<double>& sorted, double percent, double sum)
{
	if (sorted.empty())
		return 0.0;
	double running = 0.0;
	for (double value : sorted)
	{
		running += value;
		if (running > percent * sum)
			return value;
	}
	return sorted.back();
}

inline double flipWeightedPercentileHist(const std::vector<std::size_t>& counts, double percent)
{
	const double bucketStep = 1.0 / double(counts.size());
	double       sumWeighted = 0.0;
	for (std::size_t bucket = 0; bucket < counts.size(); ++bucket)
	{
		const double weight = (double(bucket) + 0.5) * bucketStep;
		sumWeighted += double(counts[bucket]) * weight;
	}

	double      sum = 0.0;
	std::size_t index = 0;
	for (std::size_t bucket = 0; bucket < counts.size(); ++bucket)
	{
		const double weight = (double(bucket) + 0.5) * bucketStep;
		const double weightedValue = double(counts[bucket]) * weight;
		index = bucket;
		if (sum + weightedValue > percent * sumWeighted)
			break;
		sum += weightedValue;
	}

	const double weight = (double(index) + 0.5) * bucketStep;
	const double weightedValue = double(counts[index]) * weight;
	const double discrepancy = percent * sumWeighted - sum;
	const double linearWeight = (weightedValue > 0.0) ? std::clamp(discrepancy / weightedValue, 0.0, 1.0) : 0.0;
	return (double(index) + linearWeight) * bucketStep;
}

inline FLIPStats flipComputePooling(const std::vector<float>& values, int buckets, std::vector<std::size_t>* histogramOut = nullptr)
{
	FLIPStats           result;
	std::vector<double> data(values.begin(), values.end());
	double              sum = 0.0;
	for (double value : data)
	{
		sum += value;
		result.minValue = std::min(result.minValue, value);
		result.maxValue = std::max(result.maxValue, value);
	}
	result.mean = data.empty() ? 0.0 : sum / double(data.size());

	std::vector<double> sorted = data;
	std::sort(sorted.begin(), sorted.end());
	result.wmedian = flipWeightedPercentileExact(sorted, 0.5, sum);
	result.q25     = flipWeightedPercentileExact(sorted, 0.25, sum);
	result.q75     = flipWeightedPercentileExact(sorted, 0.75, sum);

	std::vector<std::size_t> histogram(size_t(std::max(buckets, 1)), 0);
	const double             bucketStep = 1.0 / double(histogram.size());
	for (double value : data)
	{
		if (value < 0.0 || value > 1.0)
		{
			++result.outOfRange;
			continue;
		}
		std::size_t bucket = std::size_t(value / bucketStep);
		if (bucket >= histogram.size())
			bucket = histogram.size() - 1;
		++histogram[bucket];
	}
	result.wmedianHist = flipWeightedPercentileHist(histogram, 0.5);
	result.q25Hist     = flipWeightedPercentileHist(histogram, 0.25);
	result.q75Hist     = flipWeightedPercentileHist(histogram, 0.75);
	if (histogramOut != nullptr)
		*histogramOut = std::move(histogram);
	return result;
}

}   // namespace FzbRenderer
