#pragma once

#include <deal.II/base/point.h>

#include <deal.II/grid/tria_accessor.h>
#include <deal.II/grid/tria_iterator.h>

#include <deal.II/particles/particle_accessor.h>
#include <deal.II/particles/particle_handler.h>

#include <algorithm>
#include <iterator>
#include <random>
#include <vector>

/**
 * Generates @p n_total_particles reproducible random particle positions in the 
 * unit square.
 */
template <int dim, typename number>
std::vector<dealii::Point<dim, number>>
generate_particle_positions(const unsigned n_total_particles)
{
  std::vector<dealii::Point<dim, number>> particle_positions;
  particle_positions.reserve(n_total_particles);
  std::mt19937                           gen(777);
  std::uniform_real_distribution<number> dist(0.0, 1.0);
  for (unsigned int i = 0; i < n_total_particles; ++i)
    {
      if constexpr (dim == 2)
        particle_positions.emplace_back(dist(gen), dist(gen));
      else if constexpr (dim == 3)
        particle_positions.emplace_back(dist(gen), dist(gen), dist(gen));
      else
        static_assert(dim == 2 || dim == 3,
                      "Only dimensions 2 and 3 are supported.");
    }
  return particle_positions;
}

/**
 * Returns a reproducible random iterator in [ @p begin, @p end ).
 */
template <typename it>
it
get_random_iterator(it begin, it end)
{
  std::mt19937                    gen(777);
  std::uniform_int_distribution<> dis(0, std::distance(begin, end) - 1);

  it it_random = begin;
  std::advance(it_random, dis(gen));
  return it_random;
}

/**
 * Removes cells whose centers are farther than @p max_distance from @p origin.
 * Modifies @p cells in-place. The intention behind this function s to perform
 * the fine grained search on an already narrowed down set of candidates.
 */
template <int dim, typename number>
void
final_relevant_cell_search(
  std::vector<dealii::TriaIterator<dealii::CellAccessor<dim>>> &cells,
  const number                                                  max_distance,
  const dealii::Point<dim, number>                             &origin)
{
  auto new_end = std::remove_if(
    cells.begin(),
    cells.end(),
    [&](const dealii::TriaIterator<dealii::CellAccessor<dim>> &cell) {
      return origin.distance(cell->center()) > max_distance;
    });
  cells.erase(new_end, cells.end());
}

/**
 * Shrinks each particle range to positions within @p max_distance of @p origin,
 * then removes empty ranges. Modifies @p particle_ranges in-place. As above, the
 * intention behind this function s to perform the fine grained search on an
 * already narrowed down set of candidates.
 */
template <int dim, typename number>
void
final_relevant_particle_search(
  std::vector<
    typename dealii::Particles::ParticleHandler<dim>::particle_iterator_range>
                                   &particle_ranges,
  const number                      max_distance,
  const dealii::Point<dim, number> &origin)
{
  for (auto &range : particle_ranges)
    {
      auto new_end = std::remove_if(
        range.begin(),
        range.end(),
        [&](const dealii::Particles::ParticleAccessor<dim> &particle) {
          return origin.distance(particle.get_location()) > max_distance;
        });
      range = typename dealii::Particles::ParticleHandler<
        dim>::particle_iterator_range(range.begin(), new_end);
    }

  // remove empty ranges
  auto new_end =
    std::remove_if(particle_ranges.begin(),
                   particle_ranges.end(),
                   [](const typename dealii::Particles::ParticleHandler<
                      dim>::particle_iterator_range &range) {
                     return range.begin() == range.end();
                   });
  particle_ranges.erase(new_end, particle_ranges.end());
}

/**
 * As above but works on a vector of iterators and not iterator ranges.
 */
template <int dim, typename number>
void
final_relevant_particle_search(
  std::vector<
    typename dealii::Particles::ParticleHandler<dim>::particle_iterator>
                                   &particle_iterators,
  const number                      max_distance,
  const dealii::Point<dim, number> &origin)
{
  auto new_end = std::remove_if(
    particle_iterators.begin(),
    particle_iterators.end(),
    [&](
      const typename dealii::Particles::ParticleHandler<dim>::particle_iterator
        &particle) {
      return origin.distance(particle->get_location()) > max_distance;
    });
  particle_iterators.erase(new_end, particle_iterators.end());
}