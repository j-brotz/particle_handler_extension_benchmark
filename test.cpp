#include <deal.II/base/config.h>

#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>
#include <deal.II/grid/tria_accessor.h>
#include <deal.II/grid/tria_iterator.h>

#include <deal.II/particles/particle_accessor.h>
#include <deal.II/particles/particle_handler.h>
#include <deal.II/particles/particle_iterator.h>

#include <Kokkos_Core.hpp>
#include <gtest/gtest.h>

#include <vector>

#include "arborx_algorithms.hpp"
#include "particle_handler_algorithms.hpp"
#include "utils.hpp"

using namespace dealii;

constexpr int      dim                = 2;
constexpr int      n_tria_refinements = 4;
constexpr double   particle_radius    = 0.1;
constexpr unsigned n_particles        = 100;

class ParticleSearchAlgorithmTest : public ::testing::Test
{
protected:
  ParticleSearchAlgorithmTest()
    : mapping(1)
    , particle_handler(tria, mapping)
  {
    GridGenerator::hyper_cube(tria, 0.0, 1.0);
    tria.refine_global(n_tria_refinements);

    particle_handler.insert_particles(
      generate_particle_positions<dim, double>(n_particles));
  }

  Triangulation<dim>              tria;
  MappingQ<dim>                   mapping;
  Particles::ParticleHandler<dim> particle_handler;
};

// Verifies that ParticleHandler and ArborX algorithms produce identical
// contact particle lists for a randomly selected particle.
TEST_F(ParticleSearchAlgorithmTest, ContactParticleTest)
{
  Particles::ParticleIterator<dim> particle_of_interest =
    get_random_iterator(particle_handler.begin(), particle_handler.end());

  auto contact_particles =
    ParticleHandlerAlgorithms::find_relevant_contact_particles<dim, double>(
      particle_handler, *particle_of_interest, particle_radius);

  auto arborx_contact_particles =
    ArborXAlgorithms::FindRelevantContactParticles<dim, double>(
      particle_of_interest, particle_handler, particle_radius)();

  std::vector<dealii::types::particle_index> contact_particle_ids_handler;
  for (const auto &particle_range : contact_particles)
    {
      for (const auto &particle : particle_range)
        {
          contact_particle_ids_handler.push_back(particle.get_id());
        }
    }
  std::sort(contact_particle_ids_handler.begin(),
            contact_particle_ids_handler.end());

  std::vector<dealii::types::particle_index> contact_particle_ids_arborx;
  for (const auto &particle : arborx_contact_particles)
    {
      contact_particle_ids_arborx.push_back(particle->get_id());
    }
  std::sort(contact_particle_ids_arborx.begin(),
            contact_particle_ids_arborx.end());

  ASSERT_EQ(contact_particle_ids_handler.size(),
            contact_particle_ids_arborx.size());
  for (unsigned i = 0; i < contact_particle_ids_handler.size(); ++i)
    {
      EXPECT_EQ(contact_particle_ids_handler[i],
                contact_particle_ids_arborx[i]);
    }
}

// Verifies that ParticleHandler and ArborX algorithms identify the same
// particles within a cell's influence radius.
TEST_F(ParticleSearchAlgorithmTest, CellRelevantParticlesTest)
{
  TriaIterator<CellAccessor<dim>> cell_of_interest =
    get_random_iterator(tria.active_cell_iterators().begin(),
                        tria.active_cell_iterators().end());

  auto contact_particles =
    ParticleHandlerAlgorithms::find_relevant_particles_for_cell<dim, double>(
      particle_handler, cell_of_interest, particle_radius);

  auto arborx_contact_particles =
    ArborXAlgorithms::FindRelevantParticlesForCell<dim, double>(
      cell_of_interest, particle_handler, particle_radius)();

  std::vector<dealii::types::particle_index> particle_ids_handler;
  for (const auto &particle_range : contact_particles)
    {
      for (const auto &particle : particle_range)
        {
          particle_ids_handler.push_back(particle.get_id());
        }
    }
  std::sort(particle_ids_handler.begin(), particle_ids_handler.end());

  std::vector<dealii::types::particle_index> particle_ids_arborx;
  for (const auto &particle : arborx_contact_particles)
    {
      particle_ids_arborx.push_back(particle->get_id());
    }
  std::sort(particle_ids_arborx.begin(), particle_ids_arborx.end());

  ASSERT_EQ(particle_ids_handler.size(), particle_ids_arborx.size());
  for (unsigned i = 0; i < particle_ids_handler.size(); ++i)
    {
      EXPECT_EQ(particle_ids_handler[i], particle_ids_arborx[i]);
    }
}

// Verifies that ParticleHandler and ArborX algorithms identify the same
// active cells within a particle's influence radius.
TEST_F(ParticleSearchAlgorithmTest, ParticleRelevantCellsTest)
{
  Particles::ParticleIterator<dim> particle_of_interest =
    get_random_iterator(particle_handler.begin(), particle_handler.end());

  auto particle_relevant_cells =
    ParticleHandlerAlgorithms::find_relevant_cells_for_particle<dim, double>(
      *particle_of_interest,
      particle_radius,
      tria.begin_active()->diameter() / std::sqrt(dim));

  auto arborx_particle_relevant_cells =
    ArborXAlgorithms::FindRelevantCellsForParticles<dim, double>(
      tria, particle_of_interest, particle_handler, particle_radius)();

  std::vector<dealii::types::particle_index> cell_ids_handler;
  for (const auto &cell : particle_relevant_cells)
    {
      cell_ids_handler.push_back(cell->global_active_cell_index());
    }
  std::sort(cell_ids_handler.begin(), cell_ids_handler.end());

  std::vector<dealii::types::particle_index> cell_ids_arborx;
  for (const auto &cell : arborx_particle_relevant_cells)
    {
      cell_ids_arborx.push_back(cell->global_active_cell_index());
    }
  std::sort(cell_ids_arborx.begin(), cell_ids_arborx.end());

  ASSERT_EQ(cell_ids_handler.size(), cell_ids_arborx.size());
  for (unsigned i = 0; i < cell_ids_handler.size(); ++i)
    {
      EXPECT_EQ(cell_ids_handler[i], cell_ids_arborx[i]);
    }
}

int
main(int argc, char **argv)
{
  Kokkos::initialize(argc, argv);
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}