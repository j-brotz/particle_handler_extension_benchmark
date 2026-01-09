
#include <deal.II/base/config.h>

#include <deal.II/arborx/bvh.h>

#include <deal.II/base/bounding_box.h>

#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>
#include <deal.II/grid/tria_accessor.h>
#include <deal.II/grid/tria_iterator.h>

#include <deal.II/particles/particle_accessor.h>
#include <deal.II/particles/particle_handler.h>
#include <deal.II/particles/particle_iterator.h>

#include <Kokkos_Core.hpp>
#include <benchmark/benchmark.h>

#include <memory>

#include "arborx_algorithms.hpp"
#include "particle_handler_algorithms.hpp"
#include "utils.hpp"

using namespace dealii;

constexpr int      dim                = 2;
constexpr int      n_tria_refinements = 4;
constexpr double   particle_radius    = 0.1;
constexpr unsigned n_particles        = 100;

class ParticleFieldFixture : public benchmark::Fixture
{
public:
  struct Data
  {
  public:
    explicit Data(const benchmark::State &)
      : mapping(1)
      , particle_handler(tria, mapping)
    {
      GridGenerator::hyper_cube(tria);
      tria.refine_global(n_tria_refinements);

      particle_handler.insert_particles(
        generate_particle_positions<dim, double>(n_particles));
    }

    Triangulation<dim>              tria;
    MappingQ<dim>                   mapping;
    Particles::ParticleHandler<dim> particle_handler;
  };

  std::unique_ptr<Data> data;

  void
  SetUp(benchmark::State &state) override
  {
    data = std::make_unique<Data>(state);
  }

  void
  TearDown(benchmark::State &) override
  {
    data.reset();
  }
};


BENCHMARK_F(ParticleFieldFixture, ParticleHandler_FindContactParticles)
(benchmark::State &st)
{
  Particles::ParticleIterator<dim> particle_of_interest =
    get_random_iterator(data->particle_handler.begin(),
                        data->particle_handler.end());
  for (auto _ : st)
    {
      benchmark::DoNotOptimize(
        ParticleHandlerAlgorithms::find_relevant_contact_particles<dim, double>(
          data->particle_handler, *particle_of_interest, particle_radius));
    }
}


BENCHMARK_F(ParticleFieldFixture, ParticleHandler_FindCellsForParticle)
(benchmark::State &st)
{
  Particles::ParticleIterator<dim> particle_of_interest =
    get_random_iterator(data->particle_handler.begin(),
                        data->particle_handler.end());

  const double min_cell_edge_size =
    data->tria.begin_active()->diameter() / std::sqrt(dim);
  for (auto _ : st)
    {
      benchmark::DoNotOptimize(
        ParticleHandlerAlgorithms::find_relevant_cells_for_particle<dim,
                                                                    double>(
          *particle_of_interest, particle_radius, min_cell_edge_size));
    }
}


BENCHMARK_F(ParticleFieldFixture, ParticleHandler_FindParticlesForCell)
(benchmark::State &st)
{
  TriaIterator<CellAccessor<dim>> cell_of_interest =
    get_random_iterator(data->tria.active_cell_iterators().begin(),
                        data->tria.active_cell_iterators().end());
  for (auto _ : st)
    {
      benchmark::DoNotOptimize(
        ParticleHandlerAlgorithms::find_relevant_particles_for_cell<dim,
                                                                    double>(
          data->particle_handler, cell_of_interest, particle_radius));
    }
}


BENCHMARK_F(ParticleFieldFixture, ArborX_FindContactParticles)
(benchmark::State &st)
{
  ArborXAlgorithms::FindRelevantContactParticles<dim, double>
    find_contact_particles(get_random_iterator(data->particle_handler.begin(),
                                               data->particle_handler.end()),
                           data->particle_handler,
                           particle_radius);

  for (auto _ : st)
    {
      benchmark::DoNotOptimize(find_contact_particles());
    }
}


BENCHMARK_F(ParticleFieldFixture, ArborX_FindCellsForParticle)
(benchmark::State &st)
{
  ArborXAlgorithms::FindRelevantCellsForParticles<dim, double> find_cells(
    data->tria,
    get_random_iterator(data->particle_handler.begin(),
                        data->particle_handler.end()),
    data->particle_handler,
    particle_radius);

  for (auto _ : st)
    {
      benchmark::DoNotOptimize(find_cells());
    }
}

BENCHMARK_F(ParticleFieldFixture, ArborX_FindParticlesForCell)
(benchmark::State &st)
{
  ArborXAlgorithms::FindRelevantParticlesForCell<dim, double> find_particles(
    get_random_iterator(data->tria.active_cell_iterators().begin(),
                        data->tria.active_cell_iterators().end()),
    data->particle_handler,
    particle_radius);

  for (auto _ : st)
    {
      benchmark::DoNotOptimize(find_particles());
    }
}


int
main(int argc, char **argv)
{
  Kokkos::initialize(argc, argv);
  benchmark::Initialize(&argc, argv);
  benchmark::RunSpecifiedBenchmarks();
  benchmark::Shutdown();
  return 0;
}