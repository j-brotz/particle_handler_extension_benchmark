#pragma once

#include <deal.II/arborx/access_traits.h>
#include <deal.II/arborx/bvh.h>

#include <deal.II/base/bounding_box.h>
#include <deal.II/base/point.h>

#include <deal.II/grid/tria.h>
#include <deal.II/grid/tria_accessor.h>
#include <deal.II/grid/tria_iterator.h>

#include <deal.II/particles/particle_accessor.h>
#include <deal.II/particles/particle_handler.h>

#include <vector>

#include "utils.hpp"

namespace ArborXAlgorithms
{
  namespace Internal
  {
    /**
     * Creates an axis-aligned bounding box centered on the particle
     * with dimensions extended by @p particle_radius in all directions.
     */
    template <int dim, typename number>
    dealii::BoundingBox<dim, number>
    create_bounding_box_for_particle(
      const dealii::Particles::ParticleAccessor<dim> &particle,
      const number                                    particle_radius)
    {
      dealii::Point<dim, number> location = particle.get_location();
      dealii::Point<dim, number> bottom_corner;
      dealii::Point<dim, number> top_corner;
      for (int i = 0; i < dim; ++i)
        {
          bottom_corner[i] = location[i] - particle_radius;
          top_corner[i]    = location[i] + particle_radius;
        }

      return dealii::BoundingBox<dim, number>(
        std::make_pair<dealii::Point<dim, number>, dealii::Point<dim, number>>(
          std::move(bottom_corner), std::move(top_corner)));
    }

    /**
     * Computes the minimal axis-aligned bounding box enclosing all
     * vertices of @p cell.
     */
    template <int dim, typename number>
    dealii::BoundingBox<dim, number>
    create_bounding_box_for_cell(
      const dealii::TriaIterator<dealii::CellAccessor<dim>> &cell)
    {
      dealii::Point<dim, number> p_min = cell->vertex(0);
      dealii::Point<dim, number> p_max = cell->vertex(0);
      for (const unsigned vertex_idx : cell->vertex_indices())
        {
          for (int d = 0; d < dim; ++d)
            {
              p_min[d] = std::min(p_min[d], cell->vertex(vertex_idx)[d]);
              p_max[d] = std::max(p_max[d], cell->vertex(vertex_idx)[d]);
            }
        }

      return dealii::BoundingBox<dim, number>(
        std::make_pair<dealii::Point<dim, number>, dealii::Point<dim, number>>(
          std::move(p_min), std::move(p_max)));
    }
  } // namespace Internal


  /**
   * Finds particles within a cell's influence radius using ArborX bounding
   * volume hierarchy (BVH) queries. Constructs a BVH over all particles and
   * queries it with the cell's bounding box for efficient spatial search,
   * then applies distance filtering.
   */
  template <int dim, typename number>
  class FindRelevantParticlesForCell
  {
  public:
    FindRelevantParticlesForCell(
      const dealii::TriaIterator<dealii::CellAccessor<dim>> &cell_of_interest,
      dealii::Particles::ParticleHandler<dim>               &particle_handler,
      const number                                           particle_radius)
      : particle_radius(particle_radius)
      , bb_cell_intersect(std::vector<dealii::BoundingBox<dim, number>>{
          {Internal::create_bounding_box_for_cell<dim, number>(
            cell_of_interest)}})
      , bvh_particles(
          std::invoke([&]() -> std::vector<dealii::BoundingBox<dim, number>> {
            std::vector<dealii::BoundingBox<dim, number>> boxes;
            boxes.reserve(particle_handler.n_global_particles());
            for (const dealii::Particles::ParticleAccessor<dim> &particle :
                 particle_handler)
              {
                boxes.emplace_back(
                  Internal::create_bounding_box_for_particle(particle,
                                                             particle_radius));
              }
            return boxes;
          }))
      , cell_of_interest(cell_of_interest)
      , particle_handler(particle_handler)
    {}

    std::vector<
      typename dealii::Particles::ParticleHandler<dim>::particle_iterator>
    operator()()
    {
      auto [indices, offset] = bvh_particles.query(bb_cell_intersect);

      constexpr unsigned cell_box_idx = 0;
      std::vector<
        typename dealii::Particles::ParticleHandler<dim>::particle_iterator>
        relevant_particles;
      for (int i = offset[cell_box_idx]; i < offset[cell_box_idx + 1]; ++i)
        {
          auto particle_iterator = particle_handler.begin();
          std::advance(particle_iterator, indices[i]);
          relevant_particles.push_back(particle_iterator);
        }

      final_relevant_particle_search(relevant_particles,
                                     particle_radius +
                                       0.5 * cell_of_interest->diameter(),
                                     cell_of_interest->center());

      return relevant_particles;
    }

  private:
    const number                                          particle_radius;
    dealii::ArborXWrappers::BoundingBoxIntersectPredicate bb_cell_intersect;
    dealii::ArborXWrappers::BVH                           bvh_particles;
    const dealii::TriaIterator<dealii::CellAccessor<dim>> cell_of_interest;
    const dealii::Particles::ParticleHandler<dim>        &particle_handler;
  };

  
  /**
   * Finds active cells within a particle's influence radius using ArborX
   * BVH queries. Constructs a BVH over all active cells and queries it with the
   * particle's bounding box, then applies distance filtering on the reduced
   * set.
   */
  template <int dim, typename number>
  class FindRelevantCellsForParticles
  {
  public:
    FindRelevantCellsForParticles(
      const dealii::Triangulation<dim> &tria,
      const typename dealii::Particles::ParticleHandler<dim>::particle_iterator
                                               particle_of_interest,
      dealii::Particles::ParticleHandler<dim> &particle_handler,
      const number                             particle_radius)
      : particle_radius(particle_radius)
      , particle_of_interest(particle_of_interest)
      , bb_particle_intersect(std::vector<dealii::BoundingBox<dim, number>>{
          {Internal::create_bounding_box_for_particle<dim, number>(
            *particle_of_interest,
            particle_radius)}})
      , bvh_cells(
          std::invoke([&]() -> std::vector<dealii::BoundingBox<dim, number>> {
            std::vector<dealii::BoundingBox<dim, number>> boxes;
            boxes.reserve(tria.n_active_cells());
            for (const auto &cell : tria.active_cell_iterators())
              {
                boxes.emplace_back(
                  Internal::create_bounding_box_for_cell<dim, number>(cell));
              }
            return boxes;
          }))
      , particle_handler(particle_handler)
      , tria(tria)
    {}

    std::vector<dealii::TriaIterator<dealii::CellAccessor<dim>>>
    operator()()
    {
      auto [indices, offset] = bvh_cells.query(bb_particle_intersect);

      constexpr unsigned particle_box_idx = 0;
      std::vector<dealii::TriaIterator<dealii::CellAccessor<dim>>>
        relevant_cells;
      relevant_cells.reserve(
        std::pow(std::ceil(2 * particle_radius /
                           (tria.begin_active()->diameter() / std::sqrt(dim))),
                 dim));
      for (int i = offset[particle_box_idx]; i < offset[particle_box_idx + 1];
           ++i)
        {
          auto cell_iterator = tria.begin_active();
          std::advance(cell_iterator, indices[i]);
          relevant_cells.push_back(cell_iterator);
        }

      final_relevant_cell_search(relevant_cells,
                                 particle_radius,
                                 particle_of_interest->get_location());

      return relevant_cells;
    }

  private:
    const number particle_radius;
    const typename dealii::Particles::ParticleHandler<dim>::particle_iterator
                                                          particle_of_interest;
    dealii::ArborXWrappers::BoundingBoxIntersectPredicate bb_particle_intersect;
    dealii::ArborXWrappers::BVH                           bvh_cells;
    const dealii::Particles::ParticleHandler<dim>        &particle_handler;
    const dealii::Triangulation<dim>                     &tria;
  };

  /**
   * Finds contact particles (assuming particles of the same size) of a given
   * particle using ArborX BVH queries. Constructs a BVH over all particles and
   * queries it with the particle's bounding box. Finally it applies distance
   * filtering on the reduced set.
   */
  template <int dim, typename number>
  class FindRelevantContactParticles
  {
  public:
    FindRelevantContactParticles(
      const typename dealii::Particles::ParticleHandler<dim>::particle_iterator
                                               particle_of_interest,
      dealii::Particles::ParticleHandler<dim> &particle_handler,
      const number                             particle_radius)
      : particle_radius(particle_radius)
      , particle_of_interest(particle_of_interest)
      , bb_particle_intersect(std::vector<dealii::BoundingBox<dim, number>>{
          {Internal::create_bounding_box_for_particle<dim, number>(
            *particle_of_interest,
            particle_radius)}})
      , bvh_particles(
          std::invoke([&]() -> std::vector<dealii::BoundingBox<dim, number>> {
            std::vector<dealii::BoundingBox<dim, number>> boxes;
            boxes.reserve(particle_handler.n_global_particles());
            for (const dealii::Particles::ParticleAccessor<dim> &particle :
                 particle_handler)
              {
                boxes.emplace_back(
                  Internal::create_bounding_box_for_particle(particle,
                                                             particle_radius));
              }
            return boxes;
          }))
      , particle_handler(particle_handler)
    {}

    std::vector<
      typename dealii::Particles::ParticleHandler<dim>::particle_iterator>
    operator()()
    {
      auto [indices, offset] = bvh_particles.query(bb_particle_intersect);

      constexpr unsigned particle_box_idx = 0;
      std::vector<
        typename dealii::Particles::ParticleHandler<dim>::particle_iterator>
        contact_particles;
      contact_particles.reserve(
        dim == 2 ?
          7 :
          13); // Estimation based on kissing number (+1 for self particle)
      for (int i = offset[particle_box_idx]; i < offset[particle_box_idx + 1];
           ++i)
        {
          auto particle_iterator = particle_handler.begin();
          std::advance(particle_iterator, indices[i]);
          contact_particles.push_back(particle_iterator);
        }

      final_relevant_particle_search(contact_particles,
                                     2 * particle_radius,
                                     particle_of_interest->get_location());

      return contact_particles;
    }

  private:
    const number particle_radius;
    const typename dealii::Particles::ParticleHandler<dim>::particle_iterator
                                                          particle_of_interest;
    dealii::ArborXWrappers::BoundingBoxIntersectPredicate bb_particle_intersect;
    dealii::ArborXWrappers::BVH                           bvh_particles;
    const dealii::Particles::ParticleHandler<dim>        &particle_handler;
  };
} // namespace ArborXAlgorithms
