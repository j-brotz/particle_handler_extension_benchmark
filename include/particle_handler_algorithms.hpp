
#pragma once

#include <deal.II/base/point.h>

#include <deal.II/grid/tria_accessor.h>
#include <deal.II/grid/tria_iterator.h>

#include <deal.II/particles/particle_accessor.h>
#include <deal.II/particles/particle_handler.h>

#include <algorithm>
#include <vector>

#include "utils.hpp"

namespace ParticleHandlerAlgorithms
{
  /**
   * Returns the finest parent cell of @p cell_of_interest for which
   * minimum_vertex_distance() >= radius.
   */
  template <int dim, typename number>
  dealii::TriaIterator<dealii::CellAccessor<dim>>
  relevant_parent_cell(
    const dealii::TriaIterator<dealii::CellAccessor<dim>> cell_of_interest,
    const number                                          radius)
  {
    dealii::TriaIterator<dealii::CellAccessor<dim>> cell = cell_of_interest;
    while (cell->minimum_vertex_distance() < radius)
      cell = cell->parent();
    return cell;
  }

  /**
   * Collects  @p cell, its face-neighbors as well as the vertex-neighbors in a vector and
   * returns it.
   */
  template <int dim, typename number>
  std::vector<dealii::TriaIterator<dealii::CellAccessor<dim>>>
  find_surrounding_cells(
    const dealii::TriaIterator<dealii::CellAccessor<dim>> &cell)
  {
    std::vector<dealii::TriaIterator<dealii::CellAccessor<dim>>> cells;
    cells.reserve(std::pow(3, dim) * (1 + 3 * (dim - 1))); // rough estimate
    cells.push_back(cell);
    for (unsigned face = 0; face < cell->n_faces(); ++face)
      {
        if (cell->at_boundary(face))
          continue;
        dealii::TriaIterator<dealii::CellAccessor<dim>> neighbor =
          cell->neighbor(face);
        cells.push_back(neighbor);
        for (unsigned neighbor_face = 0; neighbor_face < neighbor->n_faces();
             ++neighbor_face)
          if (!neighbor->at_boundary(neighbor_face) && neighbor_face != face)
            cells.push_back(neighbor->neighbor(neighbor_face));
      }
    std::sort(cells.begin(), cells.end());
    cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
    return cells;
  }

  /**
   * Returns particle ranges of particles which are in contact with
   * the given @p particle (i.e., within `2 * particle_radius`), by first
   * narrowing the potential candidates to all particles with center
   * coordinates in the parent cell of the given @p particle with a minimum
   * vertex distance of @p particle_radius and its surrounding cells on the
   * same level. The final filtering  is done in a separate step.
   */
  template <int dim, typename number>
  std::vector<
    typename dealii::Particles::ParticleHandler<dim>::particle_iterator_range>
  find_relevant_contact_particles(
    dealii::Particles::ParticleHandler<dim>        &particle_handler,
    const dealii::Particles::ParticleAccessor<dim> &particle,
    const number                                    particle_radius)
  {
    std::vector<dealii::TriaIterator<dealii::CellAccessor<dim>>>
      relevant_parent_cells = find_surrounding_cells<dim, number>(
        relevant_parent_cell<dim, number>(particle.get_surrounding_cell(),
                                          particle_radius));

    std::vector<
      typename dealii::Particles::ParticleHandler<dim>::particle_iterator_range>
      particles;
    particles.reserve(
      dim == 2 ?
        7 :
        13); // Estimation based on kissing number (+1 for self particle)
    for (const dealii::TriaIterator<dealii::CellAccessor<dim>> &cell :
         relevant_parent_cells)
      {
        auto cell_particles =
          particle_handler.particles_in_descendant_active_cells(cell, 0);

        particles.insert(particles.end(),
                         std::make_move_iterator(cell_particles.begin()),
                         std::make_move_iterator(cell_particles.end()));
      }
    final_relevant_particle_search<dim, number>(particles,
                                                2 * particle_radius,
                                                particle.get_location());

    return particles;
  }

  /**
   * This function returns all active cells that are within @p particle_radius of
   * the given @p particle. In other words it answers the question which cells are
   * occupied by the given @p particle. As above it first narrows down the potential
   * candidates to all active cells that are descendants of the parent cell of
   * the given @p particle with a minimum vertex distance of @p particle_radius and
   * its surrounding cells on the same level. The final filtering  is done in a
   * separate step.
   */
  template <int dim, typename number>
  std::vector<dealii::TriaIterator<dealii::CellAccessor<dim>>>
  find_relevant_cells_for_particle(
    const dealii::Particles::ParticleAccessor<dim> &particle,
    const number                                    particle_radius,
    const number                                    min_cell_edge_size)
  {
    std::vector<dealii::TriaIterator<dealii::CellAccessor<dim>>>
      relevant_parent_cells = find_surrounding_cells<dim, number>(
        relevant_parent_cell(particle.get_surrounding_cell(), particle_radius));

    std::vector<dealii::TriaIterator<dealii::CellAccessor<dim>>> relevant_cells;
    relevant_cells.reserve(
      std::pow(std::ceil(2 * particle_radius / min_cell_edge_size), dim));
    std::function<void(dealii::TriaIterator<dealii::CellAccessor<dim>> &)>
      lambda = [&](dealii::TriaIterator<dealii::CellAccessor<dim>> &cell) {
        if (cell->has_children())
          for (auto &child : cell->child_iterators())
            lambda(child);
        else
          relevant_cells.push_back(cell);
        return;
      };

    for (auto &parent_cell : relevant_parent_cells)
      lambda(parent_cell);

    final_relevant_cell_search(relevant_cells,
                               particle_radius,
                               particle.get_location());

    return relevant_cells;
  }

  /**
   * This function returns all particles that are within @p particle_radius of
   * the given @p cell. In other words it answers the question which particles are
   * occupying the given @p cell. As above it first narrows down the potential
   * candidates to all particles that are in the descendant active cells of the
   * parent cell of the given @p cell with a minimum vertex distance of
   * @p particle_radius and its surrounding cells on the same level. The final
   * filtering  is done in a separate step.
   */
  template <int dim, typename number>
  std::vector<
    typename dealii::Particles::ParticleHandler<dim>::particle_iterator_range>
  find_relevant_particles_for_cell(
    dealii::Particles::ParticleHandler<dim>         &particle_handler,
    dealii::TriaIterator<dealii::CellAccessor<dim>> &cell,
    const number                                     particle_radius)
  {
    std::vector<dealii::TriaIterator<dealii::CellAccessor<dim>>>
      relevant_parent_cells = find_surrounding_cells<dim, number>(
        relevant_parent_cell<dim, number>(cell, particle_radius));

    std::vector<
      typename dealii::Particles::ParticleHandler<dim>::particle_iterator_range>
      particles;
    for (const dealii::TriaIterator<dealii::CellAccessor<dim>> &cell :
         relevant_parent_cells)
      {
        auto cell_particles =
          particle_handler.particles_in_descendant_active_cells(cell, 0);

        particles.insert(particles.end(),
                         std::make_move_iterator(cell_particles.begin()),
                         std::make_move_iterator(cell_particles.end()));
      }

    final_relevant_particle_search(particles,
                                   particle_radius + 0.5 * cell->diameter(),
                                   cell->center());

    return particles;
  }
} // namespace ParticleHandlerAlgorithms
