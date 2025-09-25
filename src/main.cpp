#include <deal.II/numerics/data_out_faces.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/numerics/data_out.h>
#include <deal.II/grid/tria.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/trilinos_precondition.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/vector.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/numerics/vector_tools.h>
#include <deal.II/numerics/data_out.h>
#include <deal.II/fe/mapping_q_eulerian.h>
#include <deal.II/fe/mapping_q.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/function.h>
#include <deal.II/numerics/data_postprocessor.h>
#include <deal.II/numerics/data_component_interpretation.h>
#include <deal.II/fe/fe_values_extractors.h>
#include <deal.II/base/exceptions.h>
#include <deal.II/lac/sparse_direct.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/precondition.h>

#include <filesystem>
#include <iostream>
#include <fstream>
#include <cmath>
#include <set>
#include <functional>

using namespace dealii;

int sign(double x) {
    if (x > 0) return 1;
    if (x < 0) return -1;
    return 0;
}


template <int dim>
class StressPostprocessor2D : public DataPostprocessorTensor<dim>
{
public:
    StressPostprocessor2D(const double lambda, const double mu)
        : DataPostprocessorTensor<dim>("stress", update_gradients), lambda(lambda), mu(mu)
    {}

    virtual void evaluate_vector_field(
        const DataPostprocessorInputs::Vector<dim> &inputs,
        std::vector<Vector<double>> &computed_quantities) const override
    {
        const unsigned int n_q = inputs.solution_gradients.size();
        AssertDimension(computed_quantities.size(), n_q);

        const unsigned int n_components = dim * (dim + 1) / 2;
        AssertDimension(computed_quantities[0].size(), n_components);

        for (unsigned int p = 0; p < n_q; ++p)
        {
            const std::vector<Tensor<1, dim>> &grads = inputs.solution_gradients[p];
            SymmetricTensor<2, dim> strain;
            strain = 0;
            for (unsigned int i = 0; i < dim; ++i)
                for (unsigned int j = 0; j < dim; ++j)
                    strain[i][j] = 0.5 * (grads[i][j] + grads[j][i]);


            const double trace_strain = trace(strain);
            SymmetricTensor<2, dim> stress;
            for (unsigned int i = 0; i < dim; ++i)
                for (unsigned int j = 0; j < dim; ++j)
                    stress[i][j] = lambda * trace_strain * (i==j ? 1.0 : 0.0) + 2.0 * mu * strain[i][j];

			Tensor<1, dim> nu;   // нормаль
        Tensor<1, dim> tau;  // касательная
        nu[0] = 0.0; nu[1] = 1.0;   // нормаль вверх
        tau[0] = 1.0; tau[1] = 0.0; // касательная вдоль x
        double sigma_nu  = nu[0]*nu[0]*stress[0][0] + 2*nu[0]*nu[1]*stress[0][1] + nu[1]*nu[1]*stress[1][1];
        double sigma_tau = tau[0]*nu[0]*stress[0][0] + (tau[0]*nu[1] + tau[1]*nu[0])*stress[0][1] + tau[1]*nu[1]*stress[1][1];

        computed_quantities[p][0] = sigma_nu;
        computed_quantities[p][1] = sigma_tau;
            computed_quantities[p][2] = stress[0][1];
        }
    }

    virtual std::vector<std::string> get_names() const override
    {
        return {"sigma_xx", "sigma_yy", "sigma_xy"};
    }

    virtual std::vector<DataComponentInterpretation::DataComponentInterpretation>
    get_data_component_interpretation() const override
    {
        return {DataComponentInterpretation::component_is_scalar,
                DataComponentInterpretation::component_is_scalar,
                DataComponentInterpretation::component_is_scalar};
    }

private:
    const double lambda;
    const double mu;
};


template <int dim>
void export_upper_boundary_nodes_csv_fixed(const DoFHandler<dim> &dof_handler,
                                           const std::set<types::boundary_id> &upper_boundary_ids,
                                           const Vector<double> &solution,
                                           const Vector<double> *w_nodal,
                                           const std::string &filename,
                                           const double tol = 1e-12)
{
    const FiniteElement<dim> &fe = dof_handler.get_fe();
    const unsigned int dofs_per_cell = fe.dofs_per_cell;

    std::vector<Point<dim>> support_points(dof_handler.n_dofs());
    {
        MappingQ1<dim> mapping_q1;
        DoFTools::map_dofs_to_support_points(mapping_q1, dof_handler, support_points);
    }

    struct NodeRecord { Point<dim> p; double uy; double w; };
    std::vector<NodeRecord> records;
    records.reserve(1024);

    std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);

    std::unordered_set<types::global_dof_index> seen;

    for (const auto &cell : dof_handler.active_cell_iterators())
    {
        for (unsigned int face_no = 0; face_no < GeometryInfo<dim>::faces_per_cell; ++face_no)
        {
            if (!cell->face(face_no)->at_boundary()) continue;
            const types::boundary_id bid = cell->face(face_no)->boundary_id();
            if (upper_boundary_ids.find(bid) == upper_boundary_ids.end()) continue;

            // --- соберём геометрию лица (вершины) и определим "нормальную" ось ---
            const unsigned int n_face_vertices = GeometryInfo<dim>::vertices_per_face;
            Point<dim> vmin, vmax;
            for (unsigned int d = 0; d < dim; ++d) { vmin[d] = std::numeric_limits<double>::infinity(); vmax[d] = -std::numeric_limits<double>::infinity(); }
            for (unsigned int v = 0; v < n_face_vertices; ++v)
            {
                const Point<dim> vp = cell->face(face_no)->vertex(v);
                for (unsigned int d = 0; d < dim; ++d)
                {
                    vmin[d] = std::min(vmin[d], vp[d]);
                    vmax[d] = std::max(vmax[d], vp[d]);
                }
            }
            // Найдём ось, вдоль которой координаты вершин почти одинаковы => нормаль к лицу
            int normal_axis = -1;
            for (unsigned int d = 0; d < dim; ++d)
            {
                if (std::fabs(vmax[d] - vmin[d]) < 1e-12) { normal_axis = static_cast<int>(d); break; }
            }
            // Если не удалось определить ось (скрипт для нетипичных геометрий), просто используем центроид
            Point<dim> face_center = cell->face(face_no)->center();

            cell->get_dof_indices(local_dof_indices);

            for (unsigned int i = 0; i < dofs_per_cell; ++i)
            {
                const types::global_dof_index gd = local_dof_indices[i];
                // защитимся: уже записан?
                if (seen.find(gd) != seen.end()) continue;

                const unsigned int comp = fe.system_to_component_index(i).first;
                if (comp != 1) continue; // только y-компонента

                const Point<dim> &pt = support_points[gd];

                // проверяем, лежит ли pt на лице (в пределах tol)
                bool on_face = false;
                if (normal_axis != -1)
                {
                    // coord по нормальной оси должна равняться значению вершин
                    if (std::fabs(pt[normal_axis] - face_center[normal_axis]) <= tol)
                    {
                        // остальные координаты должны лежать в интервале [vmin, vmax] с небольшим запасом
                        bool inside_tangential = true;
                        for (unsigned int d = 0; d < dim; ++d)
                        {
                            if (static_cast<int>(d) == normal_axis) continue;
                            if (pt[d] < vmin[d] - tol || pt[d] > vmax[d] + tol) { inside_tangential = false; break; }
                        }
                        on_face = inside_tangential;
                    }
                }
                else
                {
                    // запасной вариант: точка близка к центру лица (для нетипичных конфигураций)
                    if ((pt - face_center).norm() <= 1e-8) on_face = true;
                }

                if (!on_face) continue;

                const double uy = solution[gd];
                const double wval = (w_nodal ? (*w_nodal)[gd] : std::numeric_limits<double>::quiet_NaN());

                // пометим как взятый и добавим запись
                seen.insert(gd);
                records.push_back({pt, uy, wval});
            }
        }
    }

    if (records.empty())
    {
        std::cerr << "Warning: no top-boundary y-dofs found to export.\n";
        return;
    }

    // сортируем по x (и затем по y)
    std::sort(records.begin(), records.end(),
              [](const NodeRecord &a, const NodeRecord &b) {
                  if (std::fabs(a.p[0] - b.p[0]) > 1e-12) return a.p[0] < b.p[0];
                  return a.p[1] < b.p[1];
              });

    // ... агрегация по почти-ровным координатам как у вас было (можно сохранить)
    struct Agg { Point<dim> p; double uy_sum; double w_sum; unsigned int count; };
    std::vector<Agg> agg;
    agg.reserve(records.size());
    for (const auto &r : records)
    {
        if (agg.empty())
        {
            agg.push_back({r.p, r.uy, (std::isnan(r.w) ? 0.0 : r.w), 1});
        }
        else
        {
            Agg &last = agg.back();
            if ( (std::fabs(last.p[0] - r.p[0]) <= tol) && (std::fabs(last.p[1] - r.p[1]) <= tol) )
            {
                last.uy_sum += r.uy;
                if (!std::isnan(r.w)) last.w_sum += r.w;
                ++last.count;
            }
            else
            {
                agg.push_back({r.p, r.uy, (std::isnan(r.w) ? 0.0 : r.w), 1});
            }
        }
    }

    struct OutRec { double x; double y; double uy; double w; };
    std::vector<OutRec> out;
    out.reserve(agg.size());
    for (const auto &a : agg)
    {
        OutRec orr;
        orr.x = a.p[0];
        orr.y = a.p[1];
        orr.uy = a.uy_sum / static_cast<double>(a.count);
        orr.w = (a.count > 0 ? a.w_sum / static_cast<double>(a.count) : 0.0);
        out.push_back(orr);
    }

    std::sort(out.begin(), out.end(), [](const OutRec &A, const OutRec &B){ return A.x < B.x; });

    const auto parent_path = std::filesystem::path(filename).parent_path();
    if (!parent_path.empty())
        std::filesystem::create_directories(parent_path);

    std::ofstream fout(filename);
    if (!fout.is_open())
        throw std::runtime_error("Cannot open file for writing: " + filename);

    fout << "x,y,u_y";
    if (w_nodal) fout << ",w";
    fout << "\n";
    fout << std::fixed << std::setprecision(24);

    for (const auto &r : out)
    {
        fout << r.x << "," << r.y << "," << r.uy;
        if (w_nodal) fout << "," << r.w;
        fout << "\n";
    }

    fout.close();
}

struct ContactMetrics
{
    unsigned contact_nodes = 0;
    double max_p = 0.0;
    double max_w = 0.0;
    double avg_w = 0.0;
};

template <int dim>
ContactMetrics compute_contact_metrics(const DoFHandler<dim> &dof_handler,
                                       const Vector<double> &solution,
                                       const Vector<double> &w_nodal,
                                       const Vector<double> &p_nodal,
                                       const std::vector<types::global_dof_index> &boundary_dofs,
                                       const double L_y)
{
    std::vector<Point<dim>> support_points(dof_handler.n_dofs());
    {
        MappingQ1<dim> mapping_q1;
        DoFTools::map_dofs_to_support_points(mapping_q1, dof_handler, support_points);
    }

    ContactMetrics metrics;
    double sum_w = 0.0;

    for (const auto gd : boundary_dofs)
    {
        const double y  = support_points[gd][1];
        const double uy = solution[gd];
        const double w  = w_nodal[gd];

        const double r  = L_y  - y + uy + w;
        const bool in_contact = (r < 1e-9);

        if (in_contact)
            ++metrics.contact_nodes;

        metrics.max_p = std::max(metrics.max_p, p_nodal[gd]);
        metrics.max_w = std::max(metrics.max_w, w);
        sum_w += w;
    }

    metrics.avg_w = boundary_dofs.empty() ? 0.0 : (sum_w / double(boundary_dofs.size()));
    return metrics;
}

template <int dim>
void export_vtk(const DoFHandler<dim> &dof_handler,
                const Vector<double> &solution,
                const Vector<double> &w_nodal,
                const Vector<double> &p_nodal,
                const std::string &filename,
                double E, double nu)
{
    std::filesystem::create_directories(std::filesystem::path(filename).parent_path());

    DataOut<dim> data_out;
    data_out.attach_dof_handler(dof_handler);

    std::vector<std::string> solution_names = {"u_x", "u_y"};
    data_out.add_data_vector(solution, solution_names);

    data_out.add_data_vector(w_nodal, "w");

    data_out.add_data_vector(p_nodal, "p");

    const double mu = E / (2.0 * (1.0 + nu));
    const double lambda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    StressPostprocessor2D<dim> stress_post(lambda, mu);
    data_out.add_data_vector(solution, stress_post);

    data_out.build_patches();

    std::ofstream output(filename);
    data_out.write_vtk(output);
}

template <int dim>
void export_usigma_csv(const DoFHandler<dim> &dof_handler,
                       const Vector<double> &solution,
                       const std::string &filename,
                       double E, double nu)
{
    std::filesystem::create_directories(std::filesystem::path(filename).parent_path());

    const auto &fe = dof_handler.get_fe();
    QGauss<dim> quad(fe.degree + 1);
    FEValues<dim> fe_values(fe, quad, update_values | update_gradients | update_quadrature_points);

    const double mu = E / (2.0 * (1.0 + nu));
    const double lambda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));

    std::ofstream fout(filename);
    fout << std::fixed << std::setprecision(12);
    fout << "x,y,u_x,u_y,sigma_xx,sigma_yy,sigma_xy\n";

    for (const auto &cell : dof_handler.active_cell_iterators())
    {
        fe_values.reinit(cell);
        std::vector<std::vector<Tensor<1, dim>>> sol_grads(fe_values.n_quadrature_points,
                                                           std::vector<Tensor<1, dim>>(dim));
        fe_values.get_function_gradients(solution, sol_grads);

        std::vector<Vector<double>> sol_values(fe_values.n_quadrature_points, Vector<double>(dim));
        fe_values.get_function_values(solution, sol_values);

        for (unsigned int q = 0; q < fe_values.n_quadrature_points; ++q)
        {
            const Point<dim> &pt = fe_values.quadrature_point(q);
            const double ux = sol_values[q][0];
            const double uy = sol_values[q][1];

            Tensor<2, dim> eps;
            for (unsigned int i = 0; i < dim; ++i)
                for (unsigned int j = 0; j < dim; ++j)
                    eps[i][j] = 0.5 * (sol_grads[q][i][j] + sol_grads[q][j][i]);

            SymmetricTensor<2, dim> sigma;
            sigma[0][0] = lambda * (eps[0][0] + eps[1][1]) + 2.0 * mu * eps[0][0];
            sigma[1][1] = lambda * (eps[0][0] + eps[1][1]) + 2.0 * mu * eps[1][1];
            sigma[0][1] = sigma[1][0] = 2.0 * mu * eps[0][1];

            fout << pt[0] << "," << pt[1] << "," << ux << "," << uy << ","
                 << sigma[0][0] << "," << sigma[1][1] << "," << sigma[0][1] << "\n";
        }
    }
}

template <typename Number>
void contact_problem_with_wear(
	const double L_x, const double L_y,
	const double I_x, const double I_y,
	const double indenter_point,
	const double h_x, const double h_y,
	const double tau, const double t_end,
	const double E, const double nu,
	double &k_contact,
	std::function<std::vector<double>(double, const std::vector<double> &)> f0_func,
	std::function<std::vector<double>(double, const std::vector<double> &)> f2_func,
	std::function<double(double)> alpha_func, std::string test_name,
	const unsigned int output_every = 1)
{
	constexpr int dim = 2;

	const double lambda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
	const double mu = E / (2.0 * (1.0 + nu));
	double g = 0;
	double y_indenter = L_y;
	const unsigned int nx = std::max(1u, static_cast<unsigned int>(std::round(L_x / h_x)));
	const unsigned int ny = std::max(1u, static_cast<unsigned int>(std::round(L_y / h_y)));

	Triangulation<dim> triangulation;
	GridGenerator::subdivided_hyper_rectangle(triangulation,
		{nx, ny},
		Point<dim>(0.0, 0.0),
		Point<dim>(L_x, L_y),
		true);

	for (const auto &cell : triangulation.active_cell_iterators())
	{
		for (unsigned int face = 0; face < GeometryInfo<dim>::faces_per_cell; ++face)
		{
			if (cell->face(face)->at_boundary())
			{
				cell->face(face)->set_boundary_id(0);
			}
		}
	}

	for (const auto &cell : triangulation.active_cell_iterators())
	{
		for (unsigned int face = 0; face < GeometryInfo<dim>::faces_per_cell; ++face)
		{
			if (cell->face(face)->at_boundary())
			{
				const Point<dim> fc = cell->face(face)->center();
				const double eps = 1e-12;
				if (std::fabs(fc[1] - 0.0) < eps)
				{
					cell->face(face)->set_boundary_id(1);
				}
				else if (std::fabs(fc[1] - L_y) < eps)
				{
					if ((fc[0] > indenter_point - eps) &&
						(fc[0] < indenter_point + I_x + eps))
					{
						cell->face(face)->set_boundary_id(3);
					}
					else
					{
						cell->face(face)->set_boundary_id(2);
					}
				}
			}

		}
	}

	FESystem<dim> fe(FE_Q<dim>(1), dim);
	DoFHandler<dim> dof_handler(triangulation);
	dof_handler.distribute_dofs(fe);
	const unsigned int n_dofs = dof_handler.n_dofs();
	std::vector<Point<dim>> support_points(n_dofs);
	MappingQ1<dim> mapping;
	DoFTools::map_dofs_to_support_points(mapping, dof_handler, support_points);

	std::vector<unsigned int> dof_to_component(n_dofs);
	std::vector<types::global_dof_index> local_dof_indices(fe.dofs_per_cell);
	for (const auto &cell : dof_handler.active_cell_iterators())
	{
		cell->get_dof_indices(local_dof_indices);
		for (unsigned int i = 0; i < fe.dofs_per_cell; ++i)
		{
			const unsigned int comp = fe.system_to_component_index(i).first;
			const types::global_dof_index gd = local_dof_indices[i];
			dof_to_component[gd] = comp;
		}
	}
	std::cout << "Number of DOFs: " << dof_handler.n_dofs() << std::endl;

	AffineConstraints<double> constraints;
	DoFTools::make_hanging_node_constraints(dof_handler, constraints);
	VectorTools::interpolate_boundary_values(dof_handler, 1, Functions::ZeroFunction<dim>(dim), constraints);
	constraints.close();

	std::set<types::global_dof_index> boundary_dofs_set;
	const unsigned int dofs_per_cell = fe.dofs_per_cell;
	for (const auto &cell : dof_handler.active_cell_iterators())
	{
		for (unsigned int face = 0; face < GeometryInfo<dim>::faces_per_cell; ++face)
		{
			if (cell->face(face)->at_boundary() && cell->face(face)->boundary_id() == 3)
			{
				cell->get_dof_indices(local_dof_indices);
				for (unsigned int i = 0; i < dofs_per_cell; ++i)
				{
					const unsigned int comp = fe.system_to_component_index(i).first;
					if (comp == 1)
						boundary_dofs_set.insert(local_dof_indices[i]);
				}
			}
		}
	}
	std::vector<types::global_dof_index> boundary_dofs(boundary_dofs_set.begin(), boundary_dofs_set.end());
	std::cout << "Boundary contact dofs (y-component): " << boundary_dofs.size() << std::endl;

	Vector<double> solution(dof_handler.n_dofs());
	Vector<double> solution_old(dof_handler.n_dofs());
	Vector<double> system_rhs(dof_handler.n_dofs());
	Vector<double> w_nodal(dof_handler.n_dofs());
	for (auto idx : boundary_dofs) w_nodal[idx] = 0;
	Vector<double> lambda_nodal(dof_handler.n_dofs());
	lambda_nodal = 0.0;

	DynamicSparsityPattern dsp(dof_handler.n_dofs());
	DoFTools::make_sparsity_pattern(dof_handler, dsp, constraints, false);
	SparsityPattern sparsity_pattern;
	sparsity_pattern.copy_from(dsp);
	SparseMatrix<double> system_matrix;
	system_matrix.reinit(sparsity_pattern);
	double beta = k_contact;
	const double beta_increase_factor = 10.0;
	double d_stamp = -1e-4;
	double Pi_AL = std::numeric_limits<double>::max();
	double max_diff = 0.0;

	Vector<double> node_area(dof_handler.n_dofs());
	node_area = 0.0;
	PreconditionSSOR<> preconditioner;

	QGauss<dim> quadrature_formula(2);
	QGauss<dim - 1> face_quadrature_formula(2);

	FEValues<dim> fe_values(fe, quadrature_formula,
		update_values | update_gradients | update_quadrature_points | update_JxW_values);
	FEFaceValues<dim> fe_face_values(fe, face_quadrature_formula,
		update_values | update_quadrature_points | update_normal_vectors | update_JxW_values);

	const unsigned int n_q_points = quadrature_formula.size();
	const unsigned int n_face_q_points = face_quadrature_formula.size();

	StressPostprocessor2D<dim> stress_pp(lambda, mu);

	constraints.distribute(solution);

	std::set<types::global_dof_index> contact_boundary_dofs;
	std::vector<types::global_dof_index> face_dof_indices(fe.dofs_per_face);

	for (const auto &cell : dof_handler.active_cell_iterators())
		for (unsigned int face=0; face<GeometryInfo<dim>::faces_per_cell; ++face)
			if (cell->face(face)->at_boundary() &&
				cell->face(face)->boundary_id() == 3)
			{
				cell->face(face)->get_dof_indices(face_dof_indices);
				contact_boundary_dofs.insert(face_dof_indices.begin(), face_dof_indices.end());
			}


	unsigned int time_step = 0;

	for (double t = 0.0; t <= t_end + 1e-12; t += tau)
	{
		double lambda_q = 0.0;
		std::cout << "Time step " << time_step << ", t = " << t << std::endl;
		solution_old = solution;

		const unsigned int max_newton_iter = 100;
		const double newton_tol = 1e-1;

		SparseMatrix<double> K_elast;
		Vector<double> F_global;
		K_elast.reinit(sparsity_pattern);
		F_global.reinit(dof_handler.n_dofs());
		K_elast = 0;
		F_global = 0;
		std::vector<types::global_dof_index> local_dof_indices(fe.dofs_per_cell);

		for (const auto &cell : dof_handler.active_cell_iterators())
		{
			fe_values.reinit(cell);
			FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);
			Vector<double> cell_rhs_local(dofs_per_cell);
			cell_matrix = 0;
			cell_rhs_local = 0;

			for (unsigned int q = 0; q < n_q_points; ++q)
			{
				const Point<dim> qp = fe_values.quadrature_point(q);
				std::vector<double> x_q = {qp[0], qp[1]};
				std::vector<double> f0_val = f0_func(t, x_q);

				for (unsigned int i = 0; i < dofs_per_cell; ++i)
				{
					const unsigned int comp_i = fe.system_to_component_index(i).first;
					const Tensor<1, dim> phi_i_grad = fe_values.shape_grad(i, q);
					SymmetricTensor<2, dim> strain_i;
					strain_i = 0;
					if (comp_i == 0)
					{
						strain_i[0][0] = phi_i_grad[0];
						strain_i[0][1] = 0.5 * phi_i_grad[1];
						strain_i[1][1] = 0.0;
					}
					else
					{
						strain_i[0][0] = 0.0;
						strain_i[0][1] = 0.5 * phi_i_grad[0];
						strain_i[1][1] = phi_i_grad[1];
					}

					for (unsigned int j = 0; j < dofs_per_cell; ++j)
					{
						const unsigned int comp_j = fe.system_to_component_index(j).first;
						const Tensor<1, dim> phi_j_grad = fe_values.shape_grad(j, q);
						SymmetricTensor<2, dim> strain_j;
						strain_j = 0;
						if (comp_j == 0)
						{
							strain_j[0][0] = phi_j_grad[0];
							strain_j[0][1] = 0.5 * phi_j_grad[1];
							strain_j[1][1] = 0.0;
						}
						else
						{
							strain_j[0][0] = 0.0;
							strain_j[0][1] = 0.5 * phi_j_grad[0];
							strain_j[1][1] = phi_j_grad[1];
						}

						const double tr_i = strain_i[0][0] + strain_i[1][1];
						const double tr_j = strain_j[0][0] + strain_j[1][1];
						const double strain_dot = scalar_product(strain_i, strain_j);
						cell_matrix(i, j) += (lambda * tr_i * tr_j + 2.0 * mu * strain_dot) * fe_values.JxW(q);
					}

					cell_rhs_local(i) += f0_val[comp_i] * fe_values.shape_value(i, q) * fe_values.JxW(q);
				}
			}

			for (unsigned int face_no = 0; face_no < GeometryInfo<dim>::faces_per_cell; ++face_no)
			{
				if (cell->face(face_no)->at_boundary() && cell->face(face_no)->boundary_id() == 3)
				{
					fe_face_values.reinit(cell, face_no);
					for (unsigned int q = 0; q < n_face_q_points; ++q)
					{
						const Point<dim> qp = fe_face_values.quadrature_point(q);
						std::vector<double> x_q = {qp[0], qp[1]};
						std::vector<double> f2_val = f2_func(t, x_q);

						for (unsigned int i = 0; i < dofs_per_cell; ++i)
						{
							const unsigned int comp_i = fe.system_to_component_index(i).first;
							const double phi_i = fe_face_values.shape_value(i, q);
							cell_rhs_local(i) += f2_val[comp_i] * phi_i * fe_face_values.JxW(q);
						}
					}
				}
			}

			cell->get_dof_indices(local_dof_indices);
			constraints.distribute_local_to_global(cell_matrix, cell_rhs_local, local_dof_indices, K_elast, F_global);
		}

		constraints.condense(K_elast, F_global);

		double F_ext = 0.0;
		for (const auto &cell : dof_handler.active_cell_iterators())
		{
			for (unsigned f = 0; f < GeometryInfo<dim>::faces_per_cell; ++f)
			{
				if (!(cell->face(f)->at_boundary() && cell->face(f)->boundary_id() == 3)) continue;
				fe_face_values.reinit(cell, f);
				for (unsigned q = 0; q < n_face_q_points; ++q)
				{
					const Point<dim> qp = fe_face_values.quadrature_point(q);
					std::vector<double> x_q = {qp[0], qp[1]};
					std::vector<double> f2_val = f2_func(t, x_q);
					F_ext += (-f2_val[1]) * fe_face_values.JxW(q);
				}
			}
		}
		std::cout << "  External stamp force F_ext = " << F_ext << std::endl;

		double sum_diag = 0;
		unsigned int count = 0;
		for (auto gd : boundary_dofs) {
			double diag_i = K_elast.diag_element(gd);
			sum_diag += diag_i;
			++count;
		}
		double mean_diag = (count>0) ? sum_diag / count : 1.0;
		double beta_max = 100.0 * mean_diag;  // как в комментариях, но на основе mean (или Ks)

		beta = 50 * mean_diag;

		const unsigned int max_aug_iter = 25;
		const double aug_tol = 1e-4;
		bool aug_converged = false;
		Vector<double> lambda_old = lambda_nodal;


		for (unsigned int aug_iter = 0; aug_iter < max_aug_iter; ++aug_iter) {
			std::cout << "  Augmentation iter " << aug_iter << std::endl;
			solution = solution_old;
			constraints.distribute(solution);

			bool newton_converged = false;

			for (unsigned int newton_iter = 0; newton_iter < max_newton_iter; ++newton_iter)
			{
				system_matrix = 0;
				system_rhs = 0;
				system_matrix.reinit(sparsity_pattern);
				system_rhs.reinit(dof_handler.n_dofs());

				system_matrix.add(1.0, K_elast);

				Vector<double> F_contact(dof_handler.n_dofs());
				F_contact = 0;

				std::vector<types::global_dof_index> local_indices(fe.dofs_per_cell);

				for (const auto &cell : dof_handler.active_cell_iterators())
				{
					for (unsigned f = 0; f < GeometryInfo<dim>::faces_per_cell; ++f)
					{
						if (!(cell->face(f)->at_boundary() && cell->face(f)->boundary_id() == 3)) continue;
						fe_face_values.reinit(cell, f);
						cell->get_dof_indices(local_indices);

						FullMatrix<double> loc_K_contact(dofs_per_cell, dofs_per_cell);
						Vector<double> loc_F_contact(dofs_per_cell);
						loc_K_contact = 0;
						loc_F_contact = 0;

						for (unsigned int q = 0; q < n_face_q_points; ++q)
						{
							const Point<dim> qp = fe_face_values.quadrature_point(q);
							std::vector<double> x_q = {qp[0], qp[1]};
							double u_n_q = 0.0;
							double w_q = 0.0;
							for (unsigned i = 0; i < dofs_per_cell; ++i){
								const unsigned int comp_i = fe.system_to_component_index(i).first;
								if (comp_i != 1) continue;
								const double phi_i = fe_face_values.shape_value(i, q);
								const types::global_dof_index gd = local_indices[i];
								u_n_q += solution[gd] * phi_i;
								w_q += w_nodal[gd] * phi_i;
							}

							double lambda_q = 0.0;
							for (unsigned i = 0; i < dofs_per_cell; ++i){
								const unsigned int comp_i = fe.system_to_component_index(i).first;
								if (comp_i != 1) continue;
								const double phi_i = fe_face_values.shape_value(i, q);
								const types::global_dof_index gd = local_indices[i];
								lambda_q += lambda_nodal[gd] * phi_i;
							}

							const double y_q = fe_face_values.quadrature_point(q)[1];
							const double obstacle = L_y - d_stamp; // or y_indenter + s(x) + d_stamp if profile s(x)
//							const double g_q = obstacle - y_q + w_q;    // allowed u_n <= g_q
//							const double nip = u_n_q - g_q;               // >0 => penetration
							const double nip = std::abs(u_n_q + d_stamp);
//							const double penetration = std::max(0.0, nip);
							const double penetration = nip;

//							const double penetration = std::abs(-u_n_q - d_stamp);
							const double ny = fe_face_values.normal_vector(q)[1]; // usually +1

							for (unsigned i = 0; i < dofs_per_cell; ++i)
							{
								const unsigned int comp_i = fe.system_to_component_index(i).first;
								if (comp_i != 1) continue;
								const double phi_i = fe_face_values.shape_value(i, q);
								loc_F_contact(i) += (sign(penetration) * phi_i * ny - beta * penetration * phi_i * ny) * fe_face_values.JxW(q);
							}

							if (penetration > 0.0){
								for (unsigned i = 0; i < dofs_per_cell; ++i){
									const unsigned int comp_i = fe.system_to_component_index(i).first;
									if (comp_i != 1) continue;
									const double phi_i = fe_face_values.shape_value(i, q);
									for (unsigned j = 0; j < dofs_per_cell; ++j){
										const unsigned int comp_j = fe.system_to_component_index(j).first;
										if (comp_j != 1) continue;
										const double phi_j = fe_face_values.shape_value(j, q);
										loc_K_contact(i,j) += (sign(penetration) * beta * phi_j * ny * phi_i * ny) * fe_face_values.JxW(q);
									}
								}
							}
						}

						for (unsigned int i = 0; i < dofs_per_cell; ++i)
						{
							const types::global_dof_index gi = local_indices[i];
							F_contact[gi] += loc_F_contact(i);
							for (unsigned int j = 0; j < dofs_per_cell; ++j)
							{
								const types::global_dof_index gj = local_indices[j];
								const double val = loc_K_contact(i, j);
								if (std::fabs(val) > 0.0)
									system_matrix.add(gi, gj, val);
							}
						}
					}
				}

				Vector<double> R(dof_handler.n_dofs()), tmp(dof_handler.n_dofs());
				K_elast.vmult(tmp, solution);
				R = tmp;
				R += F_contact;
				R -= F_global;

				Vector<double> du(dof_handler.n_dofs());
				du = 0;

				#ifdef DEAL_II_WITH_UMFPACK
				try
				{
					dealii::SparseDirectUMFPACK direct;
					direct.initialize(system_matrix);
					direct.vmult(du, R);
					du *= -1.0;
				}
				catch (...)
				{
					du = 0;
				}
				#else
				{
                    SolverControl solver_control(2000, 1e-8 * R.l2_norm() + 1e-12);
                    SolverGMRES<Vector<double>> gmres(solver_control);
                    dealii::PreconditionILU precond;
                    precond.initialize(system_matrix);
                    Vector<double> du_temp(dof_handler.n_dofs());
                    du_temp = 0;
                    gmres.solve(system_matrix, du_temp, R, precond);
                    Vector<double> check(dof_handler.n_dofs());
                    system_matrix.vmult(check, du_temp);
                    check -= R;
                    const double resnorm = check.l2_norm();
                    const double tol_lin = 1e-6 * R.l2_norm() + 1e-12;
                    if (resnorm > tol_lin)
                    {
                        std::cerr << "  Linear solver (GMRES) did not reach requested tolerance: res = " << resnorm << " tol = " << tol_lin << std::endl;
                    }
                    du = du_temp;
                    du *= -1.0;
                }
				#endif

				solution += du;
				constraints.distribute(solution);

				const double du_norm = du.l2_norm();
				const double u_norm = std::max(1.0, solution.l2_norm());
				std::cout << "  Newton iter " << newton_iter << ", ||du||_2 = " << du_norm << ", ||u||_2 = " << u_norm << std::endl;
				if (aug_iter == 0) {
					double min_u_n = std::numeric_limits<double>::max();
					for (const auto gd : boundary_dofs) {
						const double u_y_node = solution[gd];
						min_u_n = std::min(min_u_n, u_y_node);
					}
					d_stamp = -min_u_n;
					std::cout << "  Initial d_stamp = " << d_stamp << std::endl;
				}
				if (du_norm < newton_tol * u_norm)
				{
					newton_converged = true;
					break;
				}
			}

			if (!newton_converged)
				std::cout << "  WARNING: Newton did not converge within " << max_newton_iter << " iterations.\n";
			double max_delta_lambda = 0.0;
			double max_penetration = 0.0;

			std::vector<Point<dim>> support_points(dof_handler.n_dofs());
			MappingQ1<dim> mapping_q1;
			DoFTools::map_dofs_to_support_points(mapping_q1, dof_handler, support_points);

			double total_lambda_force = 0.0;
			unsigned int active_contact_nodes = 0;

			for (const auto gd : boundary_dofs) {
				const double y_node = support_points[gd][1];
				const double u_y_node = solution[gd];
				const double w_node = w_nodal[gd];
				const double nip_node = u_y_node + d_stamp;
//				const double penetration = std::max(0.0, nip_node);
				const double penetration = std::abs(u_y_node + d_stamp);

				double delta = beta * nip_node;
				double lambda_new = lambda_nodal[gd] + delta;
				if (lambda_new < 0.0) lambda_new = 0.0;
				max_delta_lambda = std::max(max_delta_lambda, std::abs(lambda_new - lambda_nodal[gd]));
				max_penetration = std::max(max_penetration, penetration);

				lambda_nodal[gd] = lambda_new;
				if (lambda_nodal[gd] > 1e-6) {
					++active_contact_nodes;
				}
				total_lambda_force += lambda_nodal[gd] * node_area[gd];
			}
			std::cout << "    Total contact force = " << total_lambda_force
					  << ", F_ext = " << F_ext
					  << ", Force residual = " << F_ext - total_lambda_force
					  << ", Active contact nodes = " << active_contact_nodes << "/" << boundary_dofs.size()
						<< ", Max_penetration = " << max_penetration << std::endl;

//			d_stamp = 0.0048;

//			if (first_iteration) {
//				double max_u_n = -std::numeric_limits<double>::max();
//				for (const auto gd : boundary_dofs) {
//					const double u_y_node = solution[gd];
//					max_u_n = std::max(max_u_n, u_y_node);
//				}
//				d_stamp = -max_u_n;
//				first_iteration = false;
//				std::cout << "  Initial d_stamp = " << d_stamp << std::endl;
//			}
//			first_iteration = false;
			double Pi_AL_prev = Pi_AL;

			Vector<double> tmp(dof_handler.n_dofs());
			Pi_AL = 0;
			K_elast.vmult(tmp, solution);
			Pi_AL += 0.5 * (tmp * solution) /1e20  ;

			Pi_AL -= (F_global * solution) /1e20 ;

			for (const auto &cell : dof_handler.active_cell_iterators()) {
				for (unsigned f = 0; f < GeometryInfo<dim>::faces_per_cell; ++f) {
					if (!(cell->face(f)->at_boundary() && cell->face(f)->boundary_id() == 3)) continue;
					fe_face_values.reinit(cell, f);
					std::vector<types::global_dof_index> local_indices(fe.dofs_per_cell);
					cell->get_dof_indices(local_indices);
					for (unsigned q = 0; q < n_face_q_points; ++q) {
						double u_n_q = 0.0;
						double lambda_q = 0.0;
						for (unsigned i = 0; i < dofs_per_cell; ++i) {
							const unsigned int comp_i = fe.system_to_component_index(i).first;
							if (comp_i != 1) continue;
							const double phi_i = fe_face_values.shape_value(i, q);
							const types::global_dof_index gd = local_indices[i];
							u_n_q += solution[gd] * phi_i;
							lambda_q += lambda_nodal[gd] * phi_i;
						}
						const double nip = -u_n_q - d_stamp;
						Pi_AL += lambda_q * nip * fe_face_values.JxW(q)/1e20;
						Pi_AL += 0.5 * beta * std::max(0.0, nip) * std::max(0.0, nip) * fe_face_values.JxW(q)/1e20; // Штрафной член
					}
				}
			}
			std::cout << "  Pi_AL = " << Pi_AL << std::endl;
			double prev_diff = max_diff;
			const double tolerance = 1e-6 * L_y;
			double sum_diff = 0.0;
			for (const auto gd : boundary_dofs) {
				const double u_y_node = solution[gd];
				sum_diff += std::abs(u_y_node - d_stamp);
				if (std::abs(max_diff) < std::abs(u_y_node - d_stamp)){
					max_diff = -u_y_node - d_stamp;
				}
			}
			std::cout << "    Sum of differences = " << sum_diff << "    Max of differences = " << max_diff << std::endl;
//
			double step_factor = 200*h_y; // Начальный коэффициент шага
			const double min_step_factor = 0.001; // Минимальный допустимый шаг
			const double diff_tolerance = 1e-6 * L_y; // Толерантность для разницы приращений
			double diff_change = std::abs(max_diff - prev_diff); // Изменение приращения

			if (Pi_AL < Pi_AL_prev) {
				d_stamp += step_factor * max_diff;
				std::cout << "    Updated d_stamp = " << d_stamp << " (increased by " << step_factor * max_diff << ")" << std::endl;
				if (diff_change < diff_tolerance) {
					step_factor *= 0.5;
					if (step_factor < min_step_factor) step_factor = min_step_factor;
					std::cout << "    Step factor reduced to " << step_factor << " due to small diff_change" << std::endl;
				}
			} else {
				step_factor = -0.05;
				d_stamp += step_factor * prev_diff;
				max_diff = -max_diff;
				std::cout << "    Updated d_stamp = " << d_stamp << " (decreased by " << step_factor * prev_diff << ")" << std::endl;
				if (diff_change < diff_tolerance) {
					step_factor *= 0.5;
					if (std::abs(step_factor) < min_step_factor) step_factor = -min_step_factor;
					std::cout << "    Step factor reduced to " << step_factor << " due to small diff_change" << std::endl;
				}
			}

			prev_diff = max_diff;

			if (d_stamp >= 0.0 &&
				diff_change < diff_tolerance) {
				aug_converged = true;
				std::cout << "    Converged: max_delta_lambda = " << max_delta_lambda
						  << ", max_penetration = " << max_penetration
						  << ", force_residual = " << std::abs(F_ext - total_lambda_force)
						  << ", diff_change = " << diff_change << std::endl;
				break;
			}

			if (max_penetration > L_y/100) {
				beta = std::min(beta * 1.10, beta_max);  // Уменьшаем beta_increase_factor с 10.0 до 1.5
			} else if (max_penetration > L_y/200) {
				beta = std::min(beta * 1.20, beta_max);  // Ещё более мягкое увеличение
			}
			std::cout << "    Current beta = " << beta << std::endl;
		}

		if (!aug_converged) {
			std::cout << "  WARNING: Augmented Lagrange did not converge in " << max_aug_iter << " augmentations." << std::endl;
		}
		const double alpha_val = alpha_func(t);
		Vector<double> sigma_nu_nodal(dof_handler.n_dofs());
		Vector<double> sigma_nu_weights(dof_handler.n_dofs());
		sigma_nu_nodal = 0.0;
		sigma_nu_weights = 0.0;

		{
			FEFaceValues<dim> fe_face_local(fe, face_quadrature_formula,
				update_values | update_gradients | update_quadrature_points |
				update_JxW_values | update_normal_vectors);

			std::vector<types::global_dof_index> local_indices(dofs_per_cell);
			std::vector<std::vector<Tensor<1, dim>>> sol_grads(
				n_face_q_points, std::vector<Tensor<1, dim>>(dim));
			std::vector<Vector<double>> sol_values(
				n_face_q_points, Vector<double>(dim));

			for (const auto &cell : dof_handler.active_cell_iterators())
			{
				for (unsigned f = 0; f < GeometryInfo<dim>::faces_per_cell; ++f)
				{
					if (!(cell->face(f)->at_boundary() &&
						  cell->face(f)->boundary_id() == 3))
						continue;

					fe_face_local.reinit(cell, f);
					cell->get_dof_indices(local_indices);

					fe_face_local.get_function_gradients(solution, sol_grads);
					fe_face_local.get_function_values(solution, sol_values);

					for (unsigned q = 0; q < fe_face_local.n_quadrature_points; ++q)
					{
						// 1. тензор деформаций
						SymmetricTensor<2, dim> strain;
						strain = 0;
						for (unsigned int i = 0; i < dim; ++i)
							for (unsigned int j = 0; j < dim; ++j)
								strain[i][j] = 0.5 *
									(sol_grads[q][i][j] + sol_grads[q][j][i]);

						// 2. тензор напряжений
						const double trace_strain = trace(strain);
						SymmetricTensor<2, dim> stress;
						for (unsigned int i = 0; i < dim; ++i)
							for (unsigned int j = 0; j < dim; ++j)
								stress[i][j] = lambda * trace_strain *
												   (i == j ? 1.0 : 0.0) +
											   2.0 * mu * strain[i][j];

						// 3. нормаль к грани
						const Tensor<1, dim> normal = fe_face_local.normal_vector(q);

						// 4. нормальное напряжение sigma_nu = n^T * sigma * n
						double sigma_nu = 0.0;
						for (unsigned int i = 0; i < dim; ++i)
							for (unsigned int j = 0; j < dim; ++j)
								sigma_nu += normal[i] * stress[i][j] * normal[j];

						// 5. сборка по узлам
						for (unsigned i = 0; i < dofs_per_cell; ++i)
						{
							const unsigned int comp_i =
								fe.system_to_component_index(i).first;
							if (comp_i != 1)
								continue; // только y-компоненты
							const double phi_i = fe_face_local.shape_value(i, q);
							const types::global_dof_index gd = local_indices[i];
							const double w = phi_i * fe_face_local.JxW(q);

							sigma_nu_nodal[gd] += sigma_nu * w;
							sigma_nu_weights[gd] += w;
						}
					}
				}
			}

			// нормализация по весам
			for (types::global_dof_index i = 0;
				 i < (types::global_dof_index)dof_handler.n_dofs(); ++i)
			{
				if (sigma_nu_weights[i] > 0.0)
					sigma_nu_nodal[i] /= sigma_nu_weights[i];
				else
					sigma_nu_nodal[i] = 0.0;
			}
		}

		// обновление износа
		for (const auto gdof : boundary_dofs)
		{
			const double u_y_node = solution[gdof];
			const double y_node = support_points[gdof][1];
			const double r_node = y_node + w_nodal[gdof];
			const double penetration = std::max(0.0, -r_node);

			const double sigma_nu = sigma_nu_nodal[gdof];

			w_nodal[gdof] += tau * alpha_val * std::abs(sigma_nu);
		}

//		for (const auto gdof : boundary_dofs) {
//			// wear is proportional to contact pressure
//			const double contact_pressure = lambda_nodal[gdof]; // >= 0
//			w_nodal[gdof] += tau * alpha_val * contact_pressure;
//		}
		if (time_step % output_every == 0)
        {
            std::filesystem::create_directories(test_name);

            Vector<double> u_y_nodal(dof_handler.n_dofs());
            u_y_nodal = 0;
            {
                std::vector<types::global_dof_index> local_indices(dofs_per_cell);
                for (const auto &cell : dof_handler.active_cell_iterators())
                {
                    cell->get_dof_indices(local_indices);
                    for (unsigned i = 0; i < dofs_per_cell; ++i)
                    {
                        const unsigned int comp_i = fe.system_to_component_index(i).first;
                        if (comp_i != 1) continue;
                        const types::global_dof_index gd = local_indices[i];
                        u_y_nodal[gd] = solution[gd];
                    }
                }
            }

            Vector<double> u_y_top(dof_handler.n_dofs());
            u_y_top = 0;

            std::set<types::boundary_id> upper_ids = {2, 3};
            ComponentMask mask;
            IndexSet top_boundary_dofs = DoFTools::extract_boundary_dofs(dof_handler, mask, upper_ids);

            const unsigned int dofs_per_cell = dof_handler.get_fe().dofs_per_cell;

            std::vector<types::global_dof_index> local_indices(dofs_per_cell);
            for (const auto &cell : dof_handler.active_cell_iterators())
            {
                cell->get_dof_indices(local_indices);

                for (unsigned i = 0; i < dofs_per_cell; ++i)
                {
                    const unsigned int comp_i = dof_handler.get_fe().system_to_component_index(i).first;
                    if (comp_i != 1) continue;

                    const types::global_dof_index gd = local_indices[i];

                    if (top_boundary_dofs.is_element(gd))
                        u_y_top[gd] = solution[gd];
                }
            }

            std::vector<Point<dim>> support_points(dof_handler.n_dofs());
            {
                MappingQ1<dim> mapping_q1;
                DoFTools::map_dofs_to_support_points(mapping_q1, dof_handler, support_points);
            }

            Vector<double> r_nodal(dof_handler.n_dofs());
            r_nodal = 0;
            for (types::global_dof_index i = 0; i < (types::global_dof_index)dof_handler.n_dofs(); ++i)
            {
                  r_nodal[i] = u_y_nodal[i] + w_nodal[i];
            }

            Vector<double> p_nodal(dof_handler.n_dofs());
            Vector<double> p_nodal_weights(dof_handler.n_dofs());
            p_nodal = 0;
            p_nodal_weights = 0;

            {
                FEFaceValues<dim> fe_face_local(fe, face_quadrature_formula,
                                                update_values | update_quadrature_points | update_JxW_values);
                std::vector<types::global_dof_index> local_indices(dofs_per_cell);

                for (const auto &cell : dof_handler.active_cell_iterators())
                {
                    for (unsigned f = 0; f < GeometryInfo<dim>::faces_per_cell; ++f)
                    {
                        if (!(cell->face(f)->at_boundary() && cell->face(f)->boundary_id() == 3)) continue;
                        fe_face_local.reinit(cell, f);
                        cell->get_dof_indices(local_indices);

                        for (unsigned q = 0; q < fe_face_local.n_quadrature_points; ++q)
                        {
                            const Point<dim> qp = fe_face_local.quadrature_point(q);

                            double u_y_q = 0.0;
                            double w_q = 0.0;
                            for (unsigned i = 0; i < dofs_per_cell; ++i)
                            {
                                const unsigned int comp_i = fe.system_to_component_index(i).first;
                                if (comp_i != 1) continue;
                                const double phi_i = fe_face_local.shape_value(i, q);
                                const types::global_dof_index gd = local_indices[i];
                                u_y_q += solution[gd] * phi_i;
                                w_q += w_nodal[gd] * phi_i;
                            }
                        }
                    }
                }
            }

            for (types::global_dof_index i = 0; i < (types::global_dof_index)dof_handler.n_dofs(); ++i)
            {
                if (p_nodal_weights[i] > 0.0)
                    p_nodal[i] /= p_nodal_weights[i];
                else
                    p_nodal[i] = 0.0;
            }

			Vector<double> contact_flag(dof_handler.n_dofs());
            unsigned contact_nodes = 0;
            double max_p = 0.0, max_w = 0.0, sum_w = 0.0;
            for (types::global_dof_index i = 0; i < (types::global_dof_index)dof_handler.n_dofs(); ++i)
            {
                contact_flag[i] = (r_nodal[i] < 1e-9) ? 1.0 : 0.0;
                if (contact_flag[i] > 0.5) ++contact_nodes;
                max_p = std::max(max_p, p_nodal[i]);
                max_w = std::max(max_w, w_nodal[i]);
                sum_w += w_nodal[i];
            }
            double avg_w = (double)sum_w / (double)std::max<unsigned>(1, boundary_dofs.size());

            DataOut<dim> data_out;
            data_out.attach_dof_handler(dof_handler);

            std::vector<std::string> sol_names = {"u_x", "u_y"};
            std::vector<DataComponentInterpretation::DataComponentInterpretation> interp =
                {DataComponentInterpretation::component_is_part_of_vector, DataComponentInterpretation::component_is_part_of_vector};
            data_out.add_data_vector(solution, sol_names, DataOut<dim>::type_dof_data, interp);

            data_out.add_data_vector(solution, stress_pp);

            data_out.add_data_vector(w_nodal, "wear");
            data_out.add_data_vector(p_nodal, "p_nodal");
            data_out.add_data_vector(r_nodal, "gap");
            data_out.add_data_vector(contact_flag, "contact_flag");

            Vector<float> boundary_ids(triangulation.n_active_cells());
            for (const auto &cell : triangulation.active_cell_iterators())
            {
                float bid = -1.f;
                for (unsigned int f = 0; f < GeometryInfo<dim>::faces_per_cell; ++f)
                    if (cell->face(f)->at_boundary())
                        bid = static_cast<float>(cell->face(f)->boundary_id());
                boundary_ids[cell->active_cell_index()] = bid;
            }
            data_out.add_data_vector(boundary_ids, "boundary_id", DataOut<dim>::type_cell_data);

            MappingQEulerian<dim> mapping(2, dof_handler, solution);
            data_out.build_patches(mapping, 2);

            std::ostringstream fname;
            fname << test_name << "/solution_" << std::setw(5) << std::setfill('0') << time_step << ".vtk";
            std::ofstream output(fname.str());
            data_out.write_vtk(output);

            ContactMetrics m = compute_contact_metrics(dof_handler, solution, w_nodal,
                                                       p_nodal, boundary_dofs, L_y);
            std::cout << "Metrics: contact_nodes=" << m.contact_nodes
                      << " max_p=" << m.max_p
                      << " max_w=" << m.max_w
                      << " avg_w=" << m.avg_w << std::endl;

            export_usigma_csv(dof_handler, solution,
                              test_name + "/usigma_" + std::to_string(time_step) + ".csv",
                              E, nu);

            {
                std::ofstream metrics(test_name + "/metrics.csv", std::ios::app);
                if (time_step == 0)
                    metrics << "time_step,t,max_w,avg_w,max_p,contact_nodes\n";
                metrics << time_step << "," << t << "," << max_w << "," << avg_w << "," << max_p << "," << contact_nodes << "\n";
            }
            std::ostringstream fname_pts;
            fname_pts << test_name << "/upper_boundary_pts_"
                      << std::setw(5) << std::setfill('0') << time_step << ".csv";

            export_upper_boundary_nodes_csv_fixed<2>(dof_handler, {2,3}, solution, &w_nodal, fname_pts.str(), 1e-12);

        }
		std::cout << "FINAL D_STAMP " << d_stamp << std::endl;
        ++time_step;
    }

    std::cout << "Simulation finished." << std::endl;
}

int main(){
    std::string scenario = "test_new_h0";
    double L_x = 0.2, L_y = 0.05;
    double I_x = 0.05, I_y = 0.05;
    double indenter_corner = 0.075;
    double E = 7*1e10, nu = 0.3;
    double h_x = 0.005/1.0, h_y = 0.005/1.0;
    double k_contact = E/h_y, k_wear = 1*1e-14;
    double v_norm = 1.0;
    double rho = 1200.0;
    double f2_value = -5*1e8/I_x;
    double tau = 0.01/1.0;
    double t_end = 1.0;
    const double g_acc = 9.81;
    auto f0 = [rho, g_acc](double /*t*/, const std::vector<double> &/*x*/) -> std::vector<double> {
        return {0.0, -rho * g_acc};
    };
        auto f2 = [f2_value, tau](double t, const std::vector<double> &/*x*/) -> std::vector<double> {
            if (t > 2 + tau)
            {
                return {0.0, 0.0};
            }
            return {0.0, f2_value};
        };

    auto alpha = [k_wear, v_norm](double /*t*/) -> double {
        return k_wear * v_norm;
    };

    auto p_func_aug = [](const std::vector<double> &/*x*/, double r, double k_contact) -> double {
        const double penetration = std::max(0.0, -r);
        return 1e6 * penetration;
    };
    auto p_deriv_func = [](const std::vector<double> &/*x*/, double r, double k_contact) -> double {
        return (r < 0.0) ? 1e6 : 0.0;
    };

    contact_problem_with_wear<double>(
        L_x, L_y, I_x, I_y, indenter_corner,
        h_x, h_y, tau, t_end,
        E, nu, k_contact, f0, f2, alpha,
        scenario, 50);
    return 0;
}