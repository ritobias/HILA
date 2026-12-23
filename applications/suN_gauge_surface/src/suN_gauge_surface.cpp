#include "hila.h"
#include "gauge/staples.h"
#include "gauge/polyakov.h"
#include "gauge/stout_smear.h"

#include "gauge/sun_heatbath.h"
#include "gauge/sun_overrelax.h"
#include "checkpoint.h"
#include "tools/string_format.h"
#include <fftw3.h>

#ifndef NCOLOR
#define NCOLOR 3
#endif

using ftype = float;
using mygroup = SU<NCOLOR, ftype>;

enum class poly_limit { OFF, RANGE, AUTORANGE, PARABOLIC };

// define a struct to hold the input parameters: this
// makes it simpler to pass the values around
struct parameters {
    double beta;
    double deltab;
    int n_overrelax;
    int n_heatbath;
    int n_trajectories;
    int n_thermal;
    int n_save;
    int n_profile;
    int n_surf_spec;
    std::string config_file;
    double time_offset;
    poly_limit polyakov_pot;
    double poly_min, poly_max, poly_m2, poly_rel_tol;
    int n_tune_poly_range;
    int n_tune_poly_range_max;
    int tune_beta;
    double nf_p_new_lim;
    double tune_beta_incr;
    std::vector<int> n_smear;
    double smear_coeff;
    std::vector<int> z_smear;
    int n_surface;
    int n_dump_polyakov;
    int n_dump_sts_polyakov;
};

template <int ni, int nf>
struct bwrite_to_file_header {
    std::string fname;
    std::array<int, ni> ihead;
    std::array<double, nf> fhead;
};

template <int ni, int nf, typename T, typename iT, typename atype = hila::arithmetic_type<T>>
void bwrite_to_file(const bwrite_to_file_header<ni, nf> &header, const std::vector<T> &dat,
                    iT idump, bool first) {

    if (hila::myrank() == 0) {
        std::string fname = header.fname;
        int ibuffsize = header.ihead.size() + NDIM + 7;
        int fbuffsize = header.fhead.size();
        int buffsize = dat.size() * sizeof(T);
        std::ofstream ofile;
        if (first) {
            if (filesys_ns::exists(fname)) {
                std::string fname_temp = fname + "_temp";
                filesys_ns::rename(fname, fname_temp);
                std::ifstream ifile;
                ifile.open(fname_temp, std::ios::in | std::ios::binary);
                ofile.open(fname, std::ios::out | std::ios::binary);

                int64_t *ibuff = (int64_t *)memalloc(ibuffsize * sizeof(int64_t));
                ifile.read((char *)ibuff, ibuffsize * sizeof(int64_t));
                ibuff[0] = header.ihead.size();
                ibuff[1] = header.fhead.size();
                ibuff[2] = NDIM;
                foralldir(d) {
                    ibuff[3 + (int)d] = lattice.size(d);
                }
                ibuff[NDIM + 3] = sizeof(double);
                ibuff[NDIM + 4] = dat.size();
                ibuff[NDIM + 5] = sizeof(T);
                ibuff[NDIM + 6] = sizeof(atype);
                for (int i = 0; i < header.ihead.size(); ++i) {
                    ibuff[NDIM + 7 + i] = header.ihead[i];
                }
                ofile.write((char *)ibuff, ibuffsize * sizeof(int64_t));

                double *fbuff = (double *)memalloc(fbuffsize * sizeof(double));
                ifile.read((char *)fbuff, fbuffsize * sizeof(double));
                ofile.write((char *)header.fhead.data(), fbuffsize * sizeof(double));

                atype *buffer = (atype *)memalloc(buffsize);

                while (ifile.good()) {
                    int64_t tidump;
                    ifile.read((char *)&(tidump), sizeof(int64_t));
                    if (ifile.good() && tidump < idump) {
                        ofile.write((char *)&(tidump), sizeof(int64_t));
                        ifile.read((char *)buffer, buffsize);
                        ofile.write((char *)buffer, buffsize);
                    } else {
                        break;
                    }
                }
                ifile.close();
                ofile.close();
                free(fbuff);
                free(ibuff);
                free(buffer);
                filesys_ns::remove(fname_temp);
            } else {
                ofile.open(fname, std::ios::out | std::ios::binary);
                int64_t *ibuff = (int64_t *)memalloc(ibuffsize * sizeof(int64_t));
                ibuff[0] = header.ihead.size();
                ibuff[1] = header.fhead.size();
                ibuff[2] = NDIM;
                foralldir(d) {
                    ibuff[3 + (int)d] = lattice.size(d);
                }
                ibuff[NDIM + 3] = sizeof(double);
                ibuff[NDIM + 4] = dat.size();
                ibuff[NDIM + 5] = sizeof(T);
                ibuff[NDIM + 6] = sizeof(atype);
                for (int i = 0; i < header.ihead.size(); ++i) {
                    ibuff[NDIM + 7 + i] = header.ihead[i];
                }
                ofile.write((char *)ibuff, ibuffsize * sizeof(int64_t));

                ofile.write((char *)header.fhead.data(), fbuffsize * sizeof(double));


                ofile.close();
                free(ibuff);
            }
        }


        ofile.open(fname, std::ios::out | std::ios_base::app | std::ios::binary);
        int64_t tidump = (int64_t)idump;
        ofile.write((char *)&(tidump), sizeof(int64_t));
        ofile.write((char *)(dat.data()), sizeof(T) * dat.size());

        ofile.close();
    }
}

template <typename T>
void staplesum_db(const GaugeField<T> &U, Field<T> &staples, Direction d1, Parity par,
                  double deltab) {

    Field<T> lower;

    // zero staples just in case
    staples[par] = 0;

    foralldir(d2) if (d2 != d1) {

        // anticipate that these are needed
        // not really necessary, but may be faster
        U[d2].start_gather(d1, ALL);
        U[d1].start_gather(d2, par);

        // calculate first lower 'U' of the staple sum
        // do it on opp parity
        onsites(opp_parity(par)) {
            double m;
            if (2 * X.z() < lattice.size(e_z))
                m = 1.0 - deltab;
            else
                m = 1.0 + deltab;

            lower[X] = m * U[d2][X].dagger() * U[d1][X] * U[d2][X + d1];
        }

        // calculate then the upper 'n', and add the lower
        // lower could also be added on a separate loop
        onsites(par) {
            double m;
            if (2 * X.z() < lattice.size(e_z))
                m = 1.0 - deltab;
            else
                m = 1.0 + deltab;

            staples[X] += m * U[d2][X] * U[d1][X + d2] * U[d2][X + d1].dagger() + lower[X - d2];
        }
    }
}

template <typename group>
double measure_plaq_db(const GaugeField<group> &U, double db = 0.0) {
    Reduction<double> plaq;
    plaq.allreduce(false);

    foralldir(dir1) foralldir(dir2) if (dir1 < dir2) {
        if (db == 0.0) {
            onsites(ALL) {
                plaq += 1.0 - real(trace(U[dir1][X] * U[dir2][X + dir1] *
                                         U[dir1][X + dir2].dagger() * U[dir2][X].dagger())) /
                                  group::size();
            }
        } else {
            onsites(ALL) {
                double c;
                if (2 * X.z() < lattice.size(e_z))
                    c = 1 - db;
                else
                    c = 1 + db;

                plaq += c * (1.0 - real(trace(U[dir1][X] * U[dir2][X + dir1] *
                                              U[dir1][X + dir2].dagger() * U[dir2][X].dagger())) /
                                       group::size());
            }
        }
    }
    return plaq.value();
}

template <typename group>
double measure_action(const GaugeField<group> &U, const VectorField<Algebra<group>> &E,
                      const parameters &p) {

    auto plaq = measure_plaq_bp(U, p.deltab);

    return p.beta * plaq;
}

/////////////////////////////////////////////////////////////////////////////
/// Measure polyakov "field"
///

template <typename T, typename pT>
void measure_polyakov_field(const Field<T> &Ut, Field<pT> &pl) {
    Field<T> polyakov = Ut;

    // mult links so that polyakov[X.dir == 0] contains the polyakov loop
    for (int plane = lattice.size(e_t) - 2; plane >= 0; plane--) {

        // safe_access(polyakov) pragma allows the expression below, otherwise
        // hilapp would reject it because X and X+dir can refer to the same
        // site on different "iterations" of the loop.  However, here this
        // is restricted on single dir-plane so it works but we must tell it to hilapp.

#pragma hila safe_access(polyakov)
        onsites(ALL) {
            if (X.coordinate(e_t) == plane) {
                polyakov[X] = Ut[X] * polyakov[X + e_t];
            }
        }
    }

    onsites(ALL) if (X.coordinate(e_t) == 0) {
        pl[X] = (pT)real(trace(polyakov[X]));
    }
}

template <typename T>
void measure_polyakov_field_full(const Field<T> &Ut, Field<T> &pl) {

    Field<T> tpl[2];
    onsites (ALL) {
        tpl[0][X] = Ut[X];
    }
    int ip = 0;
    for (int i = 1; i < lattice.size(e_t); ++i) {
        onsites (ALL) {
            tpl[1 - ip][X] = Ut[X] * tpl[ip][X + e_t];
        }
        ip = 1 - ip;
    }
    onsites (ALL) {
        pl[X] = tpl[ip][X];
    }
}

template <typename T, typename pT=Complex<hila::arithmetic_type<T>>>
void measure_polyakov_field_complex(const Field<T> &Ut, Field<pT> &pl) {
    Field<T> polyakov = Ut;

    // mult links so that polyakov[X.dir == 0] contains the polyakov loop
    for (int plane = lattice.size(e_t) - 2; plane >= 0; plane--) {

        // safe_access(polyakov) pragma allows the expression below, otherwise
        // hilapp would reject it because X and X+dir can refer to the same
        // site on different "iterations" of the loop.  However, here this
        // is restricted on single dir-plane so it works but we must tell it to hilapp.

#pragma hila safe_access(polyakov)
        onsites(ALL) {
            if (X.coordinate(e_t) == plane) {
                polyakov[X] = Ut[X] * polyakov[X + e_t];
            }
        }
    }

    onsites(ALL) if (X.coordinate(e_t) == 0) {
        pl[X] = trace(polyakov[X]);
    }
}

template <typename T, typename pT = Complex<hila::arithmetic_type<T>>, typename pTZN = int>
void measure_ZN_reduced_polyakov_field_complex(const Field<T> &Ut, Field<pT> &pl,
                                               Field<pTZN> &plZN) {
    Field<T> polyakov = 1;
    Field<pTZN> polyakovZN = 0;

    // mult links so that polyakov[X.dir == 0] contains the polyakov loop
    for (int plane = lattice.size(e_t) - 1; plane >= 0; plane--) {

        // safe_access(polyakov) pragma allows the expression below, otherwise
        // hilapp would reject it because X and X+dir can refer to the same
        // site on different "iterations" of the loop.  However, here this
        // is restricted on single dir-plane so it works but we must tell it to hilapp.

#pragma hila safe_access(polyakov,polyakovZN)
        onsites (ALL) {
            if (X.coordinate(e_t) == plane) {
                int zn = 0;
                polyakov[X] = ZN_reduce(Ut[X], zn) * polyakov[X + e_t];
                polyakovZN[X] = zn + polyakovZN[X + e_t];
            }
        }
    }

    onsites (ALL)
        if (X.coordinate(e_t) == 0) {
            pl[X] = trace(polyakov[X]);
            plZN[X] = polyakovZN[X];
        }
}


/////////////////////////////////////////////////////////////////////////////

template <typename T, typename aT>
void smear_polyakov_field(Field<T> &pl, int nsmear, aT smear_coeff) {

    if (nsmear > 0) {
        Field<T> pl2 = 0;

        for (int i = 0; i < nsmear; i++) {
            onsites(ALL) if (X.coordinate(e_t) == 0) {
                pl2[X] = pl[X] + smear_coeff * (pl[X + e_x] + pl[X - e_x] + pl[X + e_y] +
                                                pl[X - e_y] + pl[X + e_z] + pl[X - e_z]);
            }

            onsites(ALL) if (X.coordinate(e_t) == 0) {
                pl[X] = pl2[X] / (1 + 6 * smear_coeff);
            }
        }
    }
}

/////////////////////////////////////////////////////////////////////////////

template <typename T, typename aT>
void smear_spat_field_full(VectorField<T> &sU, aT smear_param, int n_smear) {
    if (n_smear > 0) {
        aT coeff = smear_param / (1.0 + 2.0 * smear_param * (NDIM - 1));
        aT dcoeff = smear_param / (1.0 + 2.0 * smear_param);
        Field<T> tstap, ttstap;
        for (int ism = 0; ism < n_smear; ++ism) {
            onsites (ALL) {
                tstap[X] = 0;
            }
            foralldir (d) {
                if (d < e_t) {
                    onsites (ALL) {
                        tstap[X] += sU[d][X] * sU[e_t][X + d] * sU[d][X].dagger();
                        ttstap[X] = sU[d][X].dagger() * sU[e_t][X] * sU[d][X];
                    }
                    onsites (ALL) {
                        tstap[X] += ttstap[X - d];
                        T ustap = sU[e_t][X] * sU[d][X] * sU[e_t][X + d].dagger() +
                                  sU[e_t][X].dagger() * sU[d][X] * sU[e_t][X + d];
                        sU[d][X] = chexp((ustap * sU[d][X].dagger())
                                             .project_to_algebra_scaled(dcoeff)
                                             .expand()) *
                                   sU[d][X];
                    }
                }
            }
            onsites (ALL) {
                sU[e_t][X] = chexp((tstap[X] * sU[e_t][X].dagger())
                                       .project_to_algebra_scaled(coeff)
                                       .expand()) *
                             sU[e_t][X];
            }
        }
    }
}

template <typename T, typename aT>
void smear_spat_field_full_log(VectorField<T> &sU, aT smear_param, int n_smear) {
    if (n_smear > 0) {
        aT coeff = smear_param / (1.0 + 2.0 * smear_param * (NDIM - 1));
        Field<T> tstap, ttstap;
        Field<int> tznstap;
        Field<int> znsUt;
        for (int ism = 0; ism < n_smear; ++ism) {
            onsites (ALL) {
                tstap[X] = 0;
                tznstap[X] = 0;
                int zn = 0;
                sU[e_t][X] = ZN_reduce(sU[e_t][X], zn);
                znsUt[X] = zn;
            }
            foralldir (d) {
                if (d < e_t) {
                    onsites (ALL) {
                        tstap[X] += sU[d][X] * sU[e_t][X + d] * sU[d][X].dagger();
                        ttstap[X] = sU[d][X].dagger() * sU[e_t][X] * sU[d][X];
                        tznstap[X] += znsUt[X + d] + znsUt[X - d];
                    }
                    onsites (ALL) {
                        tstap[X] += ttstap[X - d];
                    }
                }
            }
            onsites (ALL) {
                //aT tznphase = round(coeff * (aT)(znsUt[X] + tznstap[X])) * 2.0 * M_PI / (aT)NCOLOR;
                aT tznphase = (aT)znsUt[X] * 2.0 * M_PI / (aT)NCOLOR;
                Complex<aT> znrot(cos(tznphase), sin(tznphase));
                sU[e_t][X] =
                    chexp((tstap[X] + sU[e_t][X]).project_to_algebra_scaled(coeff).expand()) *
                    znrot;
            }
        }
    }
}

template <typename T, typename aT>
void smear_spat_field_full_alldir_ZNr(VectorField<T> &sU, aT smear_param, int n_smear) {
    if (n_smear > 0) {
        aT coeff = smear_param / (1.0 + (2.0 * smear_param * (NDIM - 1)));
        aT dcoeff = coeff;
        Field<T> lstap;
        VectorField<T> ttstap;
        Field<int> znsUt;
        for (int ism = 0; ism < n_smear; ++ism) {
            onsites (ALL) {
                ttstap[e_t][X] = 0;
                int zn = 0;
                sU[e_t][X] = ZN_reduce(sU[e_t][X], zn);
                znsUt[X] = zn;
            }
            foralldir (d1) {
                if (d1 < e_t) {
                    onsites (ALL) {
                        ttstap[e_t][X] += sU[d1][X] * sU[e_t][X + d1] * sU[d1][X].dagger();
                        lstap[X] = sU[d1][X].dagger() * sU[e_t][X] * sU[d1][X];
                    }
                    onsites (ALL) {
                        ttstap[e_t][X] += lstap[X - d1];
                        ttstap[d1][X] = sU[e_t][X] * sU[d1][X] * sU[e_t][X + d1].dagger() +
                                        sU[e_t][X].dagger() * sU[d1][X] * sU[e_t][X + d1];
                    }
                    foralldir (d2) {
                        if (d2 != d1 && d2 < e_t) {
                            onsites (ALL) {
                                ttstap[d1][X] +=
                                    sU[d2][X] * sU[d1][X + d2] * sU[d2][X + d1].dagger();
                                lstap[X] = sU[d2][X].dagger() * sU[d1][X] * sU[d2][X + d1];
                            }
                            onsites (ALL) {
                                ttstap[d1][X] += lstap[X - d2];
                            }
                        }
                    }
                }
            }
            foralldir (d1) {
                onsites (ALL) {
                    sU[d1][X] = chexp((ttstap[d1][X] * sU[d1][X].dagger())
                                        .project_to_algebra_scaled(coeff)
                                        .expand()) *
                                sU[d1][X];
                }
            }
            onsites (ALL) {
                aT tznphase = (aT)znsUt[X] * 2.0 * M_PI / (aT)NCOLOR;
                Complex<aT> znrot(cos(tznphase), sin(tznphase));
                sU[e_t][X] *= znrot;
            }
        }
    }
}

template <typename T, typename aT>
void smear_spat_field_full_alldir(VectorField<T> &sU, aT smear_param,
                                  int n_smear) {
    if (n_smear > 0) {
        aT coeff = smear_param / (1.0 + (2.0 * smear_param * (NDIM - 1)));
        aT dcoeff = coeff;
        Field<T> lstap;
        VectorField<T> ttstap;
        for (int ism = 0; ism < n_smear; ++ism) {
            onsites (ALL) {
                ttstap[e_t][X] = 0;
            }
            foralldir (d1) {
                if (d1 < e_t) {
                    onsites (ALL) {
                        ttstap[e_t][X] +=
                            sU[d1][X] * sU[e_t][X + d1] * sU[d1][X].dagger();
                        lstap[X] = sU[d1][X].dagger() * sU[e_t][X] * sU[d1][X];
                    }
                    onsites (ALL) {
                        ttstap[e_t][X] += lstap[X - d1];
                        ttstap[d1][X] =
                            sU[e_t][X] * sU[d1][X] * sU[e_t][X + d1].dagger() +
                            sU[e_t][X].dagger() * sU[d1][X] * sU[e_t][X + d1];
                    }
                    foralldir (d2) {
                        if (d2 != d1 && d2 < e_t) {
                            onsites (ALL) {
                                ttstap[d1][X] +=
                                    sU[d2][X] * sU[d1][X + d2] * sU[d2][X + d1].dagger();
                                lstap[X] = sU[d2][X].dagger() * sU[d1][X] * sU[d2][X + d1];
                            }
                            onsites (ALL) {
                                ttstap[d1][X] += lstap[X - d2];
                            }
                        }
                    }
                }
            }
            foralldir (d1) {
                onsites (ALL) {
                    sU[d1][X] = chexp((ttstap[d1][X] * sU[d1][X].dagger())
                                          .project_to_algebra_scaled(coeff)
                                          .expand()) *
                                sU[d1][X];
                }
            }
        }
    }
}


/////////////////////////////////////////////////////////////////////////////

template <typename T, typename aT>
std::vector<aT> measure_polyakov_profile(Field<T> &pl, std::vector<aT> &pro1) {
    ReductionVector<aT> p(lattice.size(e_z)), p1(lattice.size(e_z));
    p.allreduce(false);
    p1.allreduce(false);
    onsites(ALL) if (X.coordinate(e_t) == 0) {
        p[X.z()] += pl[X];
        if (X.x() == 0 && X.y() == 0)
            p1[X.z()] += pl[X];
    }
    pro1 = p1.vector();
    return p.vector();
}


///////////////////////////////////////////////////////////////////////////////////

template <typename group>
void measure_plaq_profile(GaugeField<group> &U) {
    ReductionVector<float> p(lattice.size(e_z));
    p.allreduce(false);
    p.delayed(true);
    foralldir(dir1) foralldir(dir2) if (dir2 > dir1) {
        onsites(ALL) {
            p[X.z()] += 1.0 - real(trace(U[dir1][X] * U[dir2][X + dir1] *
                                         U[dir1][X + dir2].dagger() * U[dir2][X].dagger())) /
                                  group::size();
        }
    }
    p.reduce();

    for (int z = 0; z < lattice.size(e_z); z++) {
        hila::out0 << "PPLAQ " << z << ' '
                   << p[z] / (NDIM * (NDIM - 1) / 2 * lattice.volume() / lattice.size(e_z)) << '\n';
    }
}


///////////////////////////////////////////////////////////////////////////////////

template <typename group>
void measure_stuff(const GaugeField<group> &U, const parameters &p) {

    static bool first = true;

    if (first) {
        hila::out0 << "Legend:";
        if (p.polyakov_pot == poly_limit::PARABOLIC)
            hila::out0 << " -V(polyakov)";
        hila::out0 << " plaq  P.real  P.imag\n";

        first = false;
    }

    auto poly = measure_polyakov(U);

    auto plaq = measure_plaq_db(U) / (lattice.volume() * NDIM * (NDIM - 1) / 2);

    hila::out0 << "MEAS " << std::setprecision(14);

    // write the -(polyakov potential) first, this is used as a weight factor in aa
    if (p.polyakov_pot == poly_limit::PARABOLIC) {
        hila::out0 << -polyakov_potential(p, poly.real()) << ' ';
    }

    hila::out0 << plaq << ' ' << poly << '\n';
}

///////////////////////////////////////////////////////////////////////////////////

template <typename group, typename pT = Complex<hila::arithmetic_type<group>>>
void measure_polyakov_profile(GaugeField<group> &U) {
    Field<pT> pl;
    measure_polyakov_field_complex(U[e_t], pl);

    ReductionVector<pT> p(lattice.size(e_z));
    p.allreduce(false);
    onsites(ALL) if (X.coordinate(e_t) == 0) {
        p[X.z()] += pl[X];
    }

    for (int z = 0; z < lattice.size(e_z); z++) {
        hila::out0 << "PPOLY " << z << ' ' << p[z].real() / (lattice.size(e_x) * lattice.size(e_y)) << ' '
                   << p[z].imag() / (lattice.size(e_x) * lattice.size(e_y)) << '\n';
    }
}

template <typename group, typename pT = Complex<hila::arithmetic_type<group>>>
std::vector<pT> measure_polyakov_profile(const GaugeField<group> &U, Direction dz) {

    Direction dx, dy;
    foralldir(td) if (td != dz) {
        dx = td;
        break;
    }
    foralldir(td) if (td != dz && td != dx) {
        dy = td;
        break;
    }

    int size_x = lattice.size(dx);
    int size_y = lattice.size(dy);

    int area = size_x * size_y;

    Field<pT> pl;
    measure_polyakov_field_complex(U[e_t], pl);

    ReductionVector<pT> p(lattice.size(dz), 0);
    p.delayed(true).allreduce(false);
    onsites(ALL) if (X.coordinate(e_t) == 0) {
        p[X.coordinate(dz)] += pl[X] / (pT)area;
    }

    p.reduce();

    return p.vector();
}


template <typename sT, typename aT = hila::arithmetic_type<sT>>
void measure_profile(const Field<sT> &smS, Direction d, int area, std::vector<sT> &profile) {
    ReductionVector<sT> p(lattice.size(d));
    p.allreduce(false).delayed(true);
    aT iarea = (aT)1.0 / (aT)area;
    onsites(ALL) if (X.coordinate(e_t) == 0) {
        p[X.coordinate(d)] += smS[X];
    }
    p.reduce();
    profile = p.vector();
    for (int z = 0; z < lattice.size(d); z++) {
        profile[z] *= iarea;
    }
}

int z_ind(int z, Direction dz) {
    return (z + lattice.size(dz)) % lattice.size(dz);
}

template <typename sT>
void spectraldensity_surface(std::vector<sT> &surf, int size_x, int size_y,
                             std::vector<double> &npow, std::vector<int> &hits) {

    // do fft for the surface
    static bool first = true;

    static Complex<double> *buf;
    static fftw_plan fftwplan;

    int area = size_x * size_y;

    if (first) {
        first = false;

        buf = (Complex<double> *)fftw_malloc(sizeof(Complex<double>) * area);

        // note: we had x as the "fast" dimension, but fftw wants the 2nd dim to be
        // the "fast" one. thus, first y, then x.
        fftwplan = fftw_plan_dft_2d(size_y, size_x, (fftw_complex *)buf, (fftw_complex *)buf,
                                    FFTW_FORWARD, FFTW_ESTIMATE);
    }

    for (int i = 0; i < area; i++) {
        buf[i] = surf[i];
    }

    fftw_execute(fftwplan);

    int pow_size = npow.size();

    for (int i = 0; i < area; i++) {
        int x = i % size_x;
        int y = i / size_x;
        x = (x <= size_x / 2) ? x : (size_x - x);
        y = (y <= size_y / 2) ? y : (size_y - y);

        int k = x * x + y * y;
        if (k < pow_size) {
            npow[k] += buf[i].squarenorm() / ((double)area * (double)area);
            hits[k]++;
        }
    }
}


template <typename sT, typename aT>
sT measure_mean_interface_ft(const Field<sT> &smS, Direction dz, std::vector<aT> &surf, out_only int &size_x, out_only int &size_y) {

    Direction dx, dy;
    foralldir(td) if (td != dz) {
        dx = td;
        break;
    }
    foralldir(td) if (td != dz && td != dx) {
        dy = td;
        break;
    }

    size_x = lattice.size(dx);
    size_y = lattice.size(dy);

    int area = size_x * size_y;

    static std::vector<Complex<sT>> ft_basis;
    static bool first = true;

    if (first) {
        first = false;
        ft_basis.resize(lattice.size(dz));
        sT tsign = (sT)1.0;
        for (int iz = 0; iz < lattice.size(dz); ++iz) {
            sT ftarg = 2.0 * M_PI * (sT)iz / (sT)lattice.size(dz);
            ft_basis[iz].polar(tsign, ftarg);
        }
    }


    if (hila::myrank() == 0) {
        surf.resize(area);
    }

    std::vector<sT> lS;

    CoordinateVector yslice;
    foralldir(td) {
        if (td < e_t) {
            yslice[td] = -1;
        } else {
            yslice[td] = 0;
        }
    }
    Complex<sT> ftn;
    sT meanz = 0;
    for (int y = 0; y < size_y; ++y) {
        yslice[dy] = y;
        lS = smS.get_slice(yslice);
        if (hila::myrank() == 0) {
            for (int x = 0; x < size_x; ++x) {
                ftn = 0;
                for (int z = 0; z < lattice.size(dz); z++) {
                    ftn += lS[x + size_x * z] * ft_basis[z];
                }
                sT midz = (sT)arg(ftn) * (sT)lattice.size(dz) / (2.0 * M_PI);
                if (midz < 0) {
                    midz += (sT)lattice.size(dz);
                }
                surf[x + y * size_x] = M_SQRT2 * midz;
                meanz += midz;
            }
        }
    }
    meanz /= area;
    hila::broadcast(meanz);
    return meanz;
}

template <typename sT, typename pT, typename aT>
bool measure_interface(const Field<sT> &smS, Direction dz, pT surface_level, std::vector<aT> &surf1,
                       std::vector<aT> &surf2, out_only int &size_x, out_only int &size_y,
                       out_only sT &avp12, out_only sT &avp21, out_only sT &zdsloc) {

    Direction dx, dy;
    foralldir(td) if (td != dz) {
        dx = td;
        break;
    }
    foralldir(td) if (td != dz && td != dx) {
        dy = td;
        break;
    }

    size_x = lattice.size(dx);
    size_y = lattice.size(dy);

    int area = size_x * size_y;

    if (hila::myrank() == 0) {
        surf1.resize(area);
        surf2.resize(area);
    }

    std::vector<sT> line(lattice.size(dz));
    measure_profile(smS, dz, area, line);

    int startloc1 = lattice.size(dz) / 2;
    int startloc2 = startloc1 + 1;

    if (hila::myrank() == 0) {
        while (line[z_ind(startloc1, dz)] > surface_level && startloc1 > -0.5 * lattice.size(dz))
            startloc1--;
        while (line[z_ind(startloc1 + 1, dz)] <= surface_level && startloc1 < 1.5 * lattice.size(dz))
            startloc1++;
        startloc1 = z_ind(startloc1, dz);

        startloc2 = startloc1 + 1;
        while (line[z_ind(startloc2 + 1, dz)] > surface_level && startloc2 < startloc1 + lattice.size(dz))
            startloc2++;
        startloc2 = z_ind(startloc2, dz);
    }
    
    hila::broadcast(startloc1);
    hila::broadcast(startloc2);

    int dsloc = startloc2 - startloc1;
    if (startloc2 <= startloc1) {
        dsloc += lattice.size(dz);
    }



    if(abs(dsloc) > lattice.size(dz) / 5) {
        std::vector<sT> lsmS;
        CoordinateVector yslice;
        foralldir(td) {
            if(td < e_t) {
                yslice[td] = -1;
            } else {
                yslice[td] = 0;
            }
        }
        sT zsloc1 = 0, zsloc2 = 0;
        int64_t navp12 = 0, navp21 = 0;
        if (hila::myrank() == 0) {
            avp12 = 0;
            avp21 = 0;
            zdsloc = 0;
        }
        for (int y = 0; y < size_y; ++y) {
            yslice[dy] = y;
            lsmS = smS.get_slice(yslice);
            if (hila::myrank() == 0) {
                for (int x = 0; x < size_x; ++x) {
                    
                    for (int z = 0; z < lattice.size(dz); ++z) {
                        line[z] = lsmS[x + size_x * z];
                    }

                    // start search of the surface from the center between min and max
                    int z1 = startloc1;
                    while (line[z_ind(z1, dz)] > surface_level &&
                           startloc1 - z1 < lattice.size(dz) * 0.4)
                        z1--;

                    while (line[z_ind(z1 + 1, dz)] <= surface_level &&
                           z1 - startloc1 < lattice.size(dz) * 0.4)
                        z1++;

                    // do linear interpolation
                    surf1[x + y * size_x] = z1 + (surface_level - line[z_ind(z1, dz)]) /
                                                    (line[z_ind(z1 + 1, dz)] - line[z_ind(z1, dz)]);
                    zsloc1 += surf1[x + y * size_x];


                    // and locate the other surface
                    int z2 = startloc2;
                    while (line[z_ind(z2, dz)] <= surface_level &&
                           startloc2 - z2 < lattice.size(dz) * 0.4)
                        z2--;

                    while (line[z_ind(z2 + 1, dz)] > surface_level &&
                           z2 - startloc2 < lattice.size(dz) * 0.4)
                        z2++;

                    // do linear interpolation
                    surf2[x + y * size_x] = z2 + (surface_level - line[z_ind(z2, dz)]) /
                                                    (line[z_ind(z2 + 1, dz)] - line[z_ind(z2, dz)]);
                    zsloc2 += surf2[x + y * size_x];

                    int dsloc = z2 - z1;
                    if (z2 <= z1) {
                        dsloc += lattice.size(dz);
                    }

                    int sloff1 = dsloc / 5;
                    for (int i = z1 + sloff1; i < z1 + dsloc - sloff1; ++i) {
                        avp12 += line[z_ind(i, dz)];
                        ++navp12;
                    }
                    int dslocc = lattice.size(dz) - dsloc;
                    int sloff2 = dslocc / 5;
                    for (int i = z2 + sloff2; i < z2 + dslocc - sloff2; ++i) {
                        avp21 += line[z_ind(i, dz)];
                        ++navp21;
                    }
                }
            }
        }
        if (hila::myrank() == 0) {
            if (navp12 > 0) {
                avp12 /= navp12;
            }
            if (navp21 > 0) {
                avp21 /= navp21;
            }
            zsloc1 /= area;
            zsloc2 /= area;
        }

        hila::broadcast(avp12);
        hila::broadcast(avp21);
        hila::broadcast(zsloc1);
        hila::broadcast(zsloc2);


        if (zsloc2 >= lattice.size(dz)) {
            zsloc2 -= lattice.size(dz);
        }
        if (zsloc1 < 0) {
            zsloc1 += lattice.size(dz);
        }

        zdsloc = zsloc2 - zsloc1;
        if (zsloc2 <= zsloc1) {
            zdsloc += lattice.size(dz);
        }

        hila::out0 << string_format(
            "sloc1=% 6.2f, sloc2=% 6.2f, dsloc=% 6.2f, avPc=% 0.4f, avPdc=% 0.4f\n", zsloc1, zsloc2,
            zdsloc, avp21, avp12);

        return true;
    } else {
        if (hila::myrank() == 0) {
            for (int i = 0; i < area; ++i) {
                surf1[i] = 0;
                surf2[i] = 0;
            }
        }
        return false;
    }
}


template <typename sT, typename aT>
bool measure_interface_spectrum(const Field<sT> &smS, Direction dir_z, aT surface_level, int nsm,
                                int64_t idump, parameters &p, out_only sT &avp12,
                                out_only sT &avp21, out_only sT &dsloc, bool first_pow) {
    std::vector<sT> surf1, surf2;
    int size_x, size_y;
    hila::out0 << "SMEAR" << nsm << " ";
    bool ok = measure_interface(smS, dir_z, surface_level, surf1, surf2, size_x, size_y, avp12, avp21, dsloc);

    if (hila::myrank() == 0) {
        if (false) {
            for (int x = 0; x < size_x; ++x) {
                for (int y = 0; y < size_y; ++y) {
                    hila::out0 << "SURF" << nsm << ' ' << x << ' ' << y << ' '
                               << surf1[x + y * size_x] << '\n';
                }
            }
        }
        constexpr int pow_size = 200;
        std::vector<double> npow(pow_size, 0);
        std::vector<int> hits(pow_size, 0);
        if(ok) {
            if(false) {
                for (int i = 0; i < surf1.size(); ++i) {
                    surf1[i] = (surf1[i] + surf2[i]) / M_SQRT2;
                }
                spectraldensity_surface(surf1, size_x, size_y, npow, hits);
            } else {
                spectraldensity_surface(surf1, size_x, size_y, npow, hits);
                spectraldensity_surface(surf2, size_x, size_y, npow, hits);
            }
        } else {
            long area = size_x * size_y;
            for (int i = 0; i < area; ++i) {
                int x = i % size_x;
                int y = i / size_x;
                x = (x <= size_x / 2) ? x : (size_x - x);
                y = (y <= size_y / 2) ? y : (size_y - y);

                int k = x * x + y * y;
                if (k < pow_size) {
                    hits[k]++;
                }
            }
        }

        bwrite_to_file_header<3, 2 + pow_size> psh;
        psh.ihead[0] = NCOLOR;
        psh.ihead[1] = nsm;
        psh.ihead[2] = pow_size;
        psh.fhead[0] = p.beta;
        psh.fhead[1] = p.smear_coeff;
        int64_t npowmeas = 0;
        std::vector<double> powspec(pow_size);
        for (int ipow = 0; ipow < pow_size; ++ipow) {
            if (hits[ipow] > 0) {
                psh.fhead[2 + npowmeas] = ipow;
                powspec[npowmeas] = npow[ipow] / hits[ipow];
                ++npowmeas;
            }
        }
        powspec.resize(npowmeas);
        psh.fname = string_format("profile_nsm%04d", nsm);
        bwrite_to_file(psh, powspec, idump, first_pow);
    }
    return true;
}


template <typename sT, typename aT>
bool measure_interface_ft(const Field<sT> &smS, Direction dz, sT surface_level, std::vector<aT> &surf1,
                          std::vector<aT> &surf2, out_only int &size_x, out_only int &size_y) {
    Direction dx, dy;
    foralldir (td)
        if (td != dz) {
            dx = td;
            break;
        }
    foralldir (td)
        if (td != dz && td != dx) {
            dy = td;
            break;
        }

    size_x = lattice.size(dx);
    size_y = lattice.size(dy);
    int size_z = lattice.size(dz);
    int size_zr = size_z / 2;

    int area = size_x * size_y;

    static std::vector<Complex<sT>> ft_basis[2];
    static bool first = true;

    if (first) {
        first = false;
        for(int i = 0; i < 2; ++i) {    
            ft_basis[i].resize(size_zr);
            sT tsign = -(sT)(1 - 2 * i);
            for (int iz = 0; iz < size_zr; ++iz) {
                sT ftarg = M_PI * (sT)iz / (sT)size_zr;
                ft_basis[i][iz].polar(tsign, ftarg);
            }
        }
    }


    if (hila::myrank() == 0) {
        surf1.resize(area);
        surf2.resize(area);
    }

    std::vector<sT> lS;

    CoordinateVector yslice;
    foralldir (td) {
        if (td != e_t) {
            yslice[td] = -1;
        } else {
            yslice[td] = 0;
        }
    }
    Complex<sT> ftn;
    int z01 = size_zr / 2;
    int z02 = z01 + size_zr;
    aT meanz1 = 0, meanz2 = 0;
    aT zsloc1 = 0, zsloc2 = 0;
    for (int y = 0; y < size_y; ++y) {
        yslice[dy] = y;
        lS = smS.get_slice(yslice);
        if (hila::myrank() == 0) {
            for (int x = 0; x < size_x; ++x) {
                ftn = 0;
                for (int z = 0; z < size_zr; z++) {
                    ftn +=
                        (sT)2.0 * (lS[x + size_x * z_ind(z01 + z, dz)] - surface_level) * ft_basis[0][z];
                }
                zsloc1 = (aT)arg(ftn) * (aT)size_zr / M_PI + (aT)size_zr / 2 + (aT)z01;
                surf1[x + y * size_x] = zsloc1;
                meanz1 += zsloc1;

                ftn = 0;
                for (int z = 0; z < size_zr; z++) {
                    ftn +=
                        (sT)2.0 * (lS[x + size_x * z_ind(z02 + z, dz)] - surface_level) * ft_basis[1][z];
                }
                zsloc2 = (aT)arg(ftn) * (aT)size_zr / M_PI + (aT)size_zr / 2 + (aT)z02;
                surf2[x + y * size_x] = zsloc2;
                meanz2 += zsloc2;
           }
        }
    }
    meanz1 /= area;
    meanz2 /= area;

    hila::out0 << string_format("sloc1=% 6.2f, sloc2=% 6.2f, av. surface_level=% 4.3f\n", meanz1,
                                meanz2, surface_level);

    return true;
}


template <typename group>
void translate_config(GaugeField<group> &U, Direction odir1) {
    Field<group> tU;
    Direction dir1 = opp_dir(odir1);
    foralldir (dir2) {
        onsites (ALL) {
            tU[X] = U[dir2][X + dir1];
        }
        onsites (ALL) {
            U[dir2][X] = tU[X];
        }
    }
}

////////////////////////////////////////////////////////////////

template <typename group>
void update_parity_dir(GaugeField<group> &U, const parameters &p, Parity par, Direction d,
                       bool relax) {

    static hila::timer hb_timer("Heatbath");
    static hila::timer or_timer("Overrelax");
    static hila::timer staples_timer("Staplesum");

    Field<group> staples;

    staples_timer.start();
    if (p.deltab != 0)
        staplesum_db(U, staples, d, par, p.deltab);
    else
        staplesum(U, staples, d, par);
    staples_timer.stop();

    if (relax) {

        or_timer.start();
        onsites(par) {
#ifdef SUN_OVERRELAX_dFJ
            suN_overrelax_dFJ(U[d][X], staples[X], p.beta);
#else
            suN_overrelax(U[d][X], staples[X]);
#endif
        }
        or_timer.stop();

    } else {

        hb_timer.start();
        onsites(par) {
            suN_heatbath(U[d][X], staples[X], p.beta);
        }
        hb_timer.stop();
    }
}


////////////////////////////////////////////////////////////////


template <typename group>
void update(GaugeField<group> &U, const parameters &p) {

    std::array<int, 2 * NDIM> rnarr;
    for (int i = 0; i < 2 * NDIM; ++i) {
        // randomly choose a parity and a direction:
        rnarr[i] = (int)(hila::random() * 2 * NDIM);

        // randomly choose whether to do overrelaxation or heatbath update (with probabilities
        // according to specified p.n_heatbath and p.n_overrelax):
        if (hila::random() >= (double)p.n_heatbath / (p.n_heatbath + p.n_overrelax)) {
            rnarr[i] += 2 * NDIM;
        }
    }
    hila::broadcast(rnarr);

    for (int i = 0; i < 2 * NDIM; ++i) {
        bool relax = false;
        int tdp = rnarr[i];
        if (tdp >= 2 * NDIM) {
            tdp -= 2 * NDIM;
            relax = true;
        }
        int tdir = tdp / 2;
        int tpar = 1 + (tdp % 2);

        // perform the selected updates:
        update_parity_dir(U, p, Parity(tpar), Direction(tdir), relax);
    }
}


////////////////////////////////////////////////////////////////

template <typename group>
void do_trajectory(GaugeField<group> &U, const parameters &p) {

    for (int n = 0; n < p.n_heatbath + p.n_overrelax; n++) {
        update(U, p);
    }
    U.reunitarize_gauge();
}

////////////////////////////////////////////////////////////////

double polyakov_potential(const parameters &p, const double poly) {

    return p.poly_m2 * (sqr(poly - p.poly_min));
}


////////////////////////////////////////////////////////////////

bool accept_polyakov_pot(const parameters &p, const double p_now, const double p_new) {

    double dpot = polyakov_potential(p, p_new) - polyakov_potential(p, p_now);

    bool accept = hila::broadcast(hila::random() < exp(-dpot));

    return accept;
}

bool accept_polyakov_range(const parameters &p, const double p_old, const double p_now, const double p_new) {

    if (p_new >= p.poly_min && p_new <= p.poly_max)
        return true;
    if (p_new > p.poly_max && (p_new <= p_old || p_new <= p_now))
        return true;
    if (p_new < p.poly_min && (p_new >= p_old || p_new >= p_now))
        return true;
    
    return false;
}

////////////////////////////////////////////////////////////////

template <typename group>
double update_once_with_range(GaugeField<group> &U, const parameters &p, double &p_now,
                              double &p_prev, double &f_p_new, double &nf_p_new) {

    Field<group> Ut_old;

    Ut_old = U[e_t];

    std::array<int, 2 * NDIM> rnarr;
    for (int i = 0; i < 2 * NDIM; ++i) {
        // randomly choose a parity and a direction:
        rnarr[i] = (int)(hila::random() * 2 * NDIM);

        // randomly choose whether to do overrelaxation or heatbath update (with probabilities
        // according to specified p.n_heatbath and p.n_overrelax):
        if (hila::random() >= (double)p.n_heatbath / (p.n_heatbath + p.n_overrelax)) {
            rnarr[i] += 2 * NDIM;
        }
    }
    hila::broadcast(rnarr);

    double acc = 0;
    int natt = 0;
    f_p_new = 0;
    for (int i = 0; i < 2 * NDIM; ++i) {
        bool relax = false;
        int tdp = rnarr[i];
        if (tdp >= 2 * NDIM) {
            tdp -= 2 * NDIM;
            relax = true;
        }
        int tdir = tdp / 2;
        int tpar = 1 + (tdp % 2);

        Parity par = Parity(tpar);
        // perform the selected updates:
        update_parity_dir(U, p, par, Direction(tdir), relax);
        if(tdir == NDIM - 1) {
            double p_new = measure_polyakov(U).real();
            bool acc_update;
            if (p.polyakov_pot == poly_limit::PARABOLIC) {
                acc_update = accept_polyakov_pot(p, p_now, p_new);
            } else {
                acc_update = accept_polyakov_range(p, p_prev, p_now, p_new);
            }
            ++natt;
            f_p_new += p_new;
            if (acc_update) {
                p_prev = p_now;
                p_now = p_new;
                acc += 1.0;
                Ut_old[par] = U[e_t][X];
            } else {
                U[e_t][par] = Ut_old[X]; // restore rejected
            }
        }
    }

    if(natt > 0) {
        acc /= natt;
    }
    nf_p_new += (double)natt;

    return acc;
}

////////////////////////////////////////////////////////////////

template <typename group>
double trajectory_with_range(GaugeField<group> &U, const parameters &p, double &p_now,
                             double &p_prev, double &f_p_new, double &nf_p_new) {

    double acc = 0;
    double tf_p_new = 0;
    double tnf_p_new = 0;
    for (int n = 0; n < p.n_heatbath + p.n_overrelax; n++) {

        acc += update_once_with_range(U, p, p_now, p_prev, tf_p_new, tnf_p_new);

        U.reunitarize_gauge();
    }
    f_p_new += tf_p_new / (p.n_heatbath + p.n_overrelax);
    nf_p_new += tnf_p_new / (p.n_heatbath + p.n_overrelax);
    return acc / (p.n_heatbath + p.n_overrelax);
}

/////////////////////////////////////////////////////////////////

void read_parameters(parameters &p, CoordinateVector &lsize, out_only uint64_t &seed) {

    hila::input par("parameters");

    lsize = par.get("lattice size"); // reads NDIM numbers

    p.beta = par.get("beta");
    // deltab sets system to different beta on different sides, by beta*(1 +- deltab)
    // use for initial config generation only
    p.deltab = par.get("delta beta fraction");
    // trajectory length in steps
    p.n_overrelax = par.get("overrelax steps");
    p.n_heatbath = par.get("heatbath steps");
    p.n_trajectories = par.get("trajectories");
    p.n_thermal = par.get("thermalization");

    // random seed = 0 -> get seed from time
    seed = par.get("random seed");
    // save config and checkpoint
    p.n_save = par.get("traj/saved");
    // measure surface properties and print "profile"
    p.config_file = par.get("config name");

    // if polyakov range is off, do nothing with
    int p_item = par.get_item("polyakov potential", {"off", "min", "range", "autorange"});
    if (p_item == 0) {
        p.polyakov_pot = poly_limit::OFF;
        p.n_tune_poly_range = 0;
    } else if (p_item == 1) {
        p.polyakov_pot = poly_limit::PARABOLIC;
        p.poly_min = par.get();
        p.poly_m2 = par.get("mass2");
        p.n_tune_poly_range = 0;
    } else if (p_item == 2) {
        p.polyakov_pot = poly_limit::RANGE;
        Vector<2, double> r;
        r = par.get();
        p.poly_min = r[0];
        p.poly_max = r[1];
        p.n_tune_poly_range = 0;
    } else {
        p.polyakov_pot = poly_limit::AUTORANGE;
        p.poly_rel_tol = par.get();
        p.n_tune_poly_range = par.get();
        p.n_tune_poly_range_max = par.get();
    }

    // if tune beta is off, do set the variables to zero, otherwise read the values from input file
    if (par.get_item("tune beta", {"off", "%f"}) == 1) {
        p.tune_beta = 1;
        p.tune_beta_incr = par.get();
    } else {       
        p.tune_beta = 0;
        p.tune_beta_incr = 0;
    }


    if (par.get_item("updates/profile meas", {"off", "%i"}) == 1) {
        p.n_profile = par.get();
    } else {
        p.n_profile = 0;
    }

    if (par.get_item("updates/surf spec meas", {"off", "%i"}) == 1) {
        p.n_surf_spec = par.get();
    } else {
        p.n_surf_spec = 0;
    }

    if (p.n_surf_spec) {
        p.n_smear = par.get("smearing steps");
        p.smear_coeff = par.get("smear coefficient");
        p.z_smear = par.get("z smearing steps");
        p.n_surface = par.get("traj/surface");
        p.n_dump_polyakov = par.get("traj/polyakov dump");
        p.n_dump_sts_polyakov = par.get("traj/sts polyakov dump");
        if (p.n_smear.size() != p.z_smear.size()) {
            hila::out0 << "Error in input file: number of values in 'smearing steps' != 'z "
                          "smearing steps'\n";
            hila::terminate(0);
        }
    } else {
        p.n_dump_polyakov = 0;
    }

    par.close(); // file is closed also when par goes out of scope
}


int main(int argc, char **argv) {

    // hila::initialize should be called as early as possible
    hila::initialize(argc, argv);

    // hila provides an input class hila::input, which is
    // a convenient way to read in parameters from input files.
    // parameters are presented as key - value pairs, as an example
    //  " lattice size  64, 64, 64, 64"
    // is read below.
    //
    // Values are broadcast to all MPI nodes.
    //
    // .get() -method can read many different input types,
    // see file "input.h" for documentation

    parameters p;

    hila::out0 << "SU(" << mygroup::size() << ") heat bath + overrelax update\n";

    CoordinateVector lsize;
    uint64_t seed = 0;

    read_parameters(p, lsize, seed);

    // setting up the lattice is convenient to do after reading
    // the parameter
    lattice.setup(lsize);

    // Alloc gauge field
    GaugeField<mygroup> U;

    U = 1;

    // use negative trajectory for thermal
    int start_traj = -p.n_thermal;

    restore_checkpoint(U, p.config_file, p.n_trajectories, start_traj);

    // We need random number here
    if (!hila::is_rng_seeded())
        hila::seed_random(seed);

    if (start_traj >= -1 && p.deltab != 0) {
        p.deltab = 0;
        hila::out0 << "setting delta beta = 0 (trajectory beyond thermalization)" << "\n";
    }

    hila::timer update_timer("Updates");
    hila::timer measure_timer("Measurements");

    double p_prev = (double)NCOLOR;
    double p_now = measure_polyakov(U).real();
    hila::broadcast(p_now);
    double avp12 = 0, avp21 = 0;
    double dsloc = 0;

    double gavp12u = 2.0 * p_now;
    double gavp12l = 0;
    double gdsloc = lattice.size(e_z) / 2;
    std::vector<double> plaql, dslocl, avp12ul, avp12ll;
    if (p.n_tune_poly_range > 0) {
        hila::input prl_stat;
        if (prl_stat.open("poly_range_limits", false, false)) {
            // reading existing poly range limits:
            hila::out0 << "READING POLYAKOV RANGE LIMITS:\n";
            gavp12l = prl_stat.get("gavp12l");
            gavp12u = prl_stat.get("gavp12u");
            gdsloc = prl_stat.get("gdsloc");
            prl_stat.close();
        }

        p.poly_min = (1.0 - 0.5 * p.poly_rel_tol) * 0.5 * gavp12l;
        p.poly_max = (1.0 + 0.5 * p.poly_rel_tol) * 0.5 * gavp12u;
        hila::out0 << "poly min: " << p.poly_min << " , poly max: " << p.poly_max << "\n";

        avp12ul.resize(p.n_tune_poly_range, gavp12u);
        avp12ll.resize(p.n_tune_poly_range, gavp12l);
        dslocl.resize(p.n_tune_poly_range, gdsloc);
    }
    if(p.tune_beta > 0) {
        hila::input btl_stat;
        if (btl_stat.open("tuned_beta_value", false, false)) {
            // reading existing beta range limits:
            hila::out0 << "READING TUNED BETA VALUE:\n";
            p.beta = btl_stat.get("beta_tuned");
            btl_stat.close();
        }
        hila::out0 << "current beta value: " << p.beta << "\n";
    }

    bool first_pow = true;
    bool first_prof = true;
    bool run = true;
    double f_p_new = 0, nf_p_new = 0;
    for (int trajectory = start_traj; run && trajectory < p.n_trajectories; trajectory++) {

        double ttime = hila::gettime();

        update_timer.start();

        double acc = 0;
        if (p.deltab == 0 && p.polyakov_pot != poly_limit::OFF) {
            acc += trajectory_with_range(U, p, p_now, p_prev, f_p_new, nf_p_new);
        } else {
            do_trajectory(U, p);
        }

        // put sync here in order to get approx gpu timing
        hila::synchronize_threads();
        update_timer.stop();

        // trajectory is negative during thermalization
        measure_timer.start();

        hila::out0 << "Measure_start " << trajectory << '\n';

        if (p.deltab == 0 && p.polyakov_pot != poly_limit::OFF) {
            hila::out0 << "ACCP " << acc << '\n';
        }

        measure_stuff(U, p);

        if(trajectory == -1) {
            if(p.deltab!=0) {
                p.deltab = 0;
                hila::out0 << "setting delta beta=0 (end of thermalization reached)" << "\n";
            }
            if (p.n_tune_poly_range > 0) {
                p_now = measure_polyakov(U).real();
                hila::broadcast(p_now);
                avp12 = 0;
                avp21 = 0;
                dsloc = 0;
                gavp12u = 2.0 * p_now;
                gavp12l = 0;
                gdsloc = lattice.size(e_z) / 2;
                p.poly_min = (1.0 - 0.5 * p.poly_rel_tol) * 0.5 * gavp12l;
                p.poly_max = (1.0 + 0.5 * p.poly_rel_tol) * 0.5 * gavp12u;
                hila::out0 << string_format("poly min: %0.7f , poly max: %0.7f\n", p.poly_min, p.poly_max);
                for (int ipr = 0; ipr < p.n_tune_poly_range; ++ipr) {
                    avp12ul[ipr] = gavp12u;
                    avp12ll[ipr] = gavp12l;
                    dslocl[ipr] = gdsloc;
                }
            }
            f_p_new = p_now;
            nf_p_new = 1;
        }

        if (trajectory >= 0) {
            if (p.n_surf_spec && (trajectory + 1) % p.n_surf_spec == 0) {
                //measure_polyakov_surface(U, p, trajectory);
                int64_t idump = (trajectory + 1) / p.n_surf_spec;

                ftype surface_level = p_now;
                if (p.polyakov_pot == poly_limit::RANGE || p.polyakov_pot == poly_limit::AUTORANGE) {
                    surface_level = 0.5 * (p.poly_min + p.poly_max);
                }
                hila::out0 << string_format("SURFLEV %0.7f\n", surface_level);


                Field<double> smS, tsmS, tsmS2;

                measure_polyakov_field(U[e_t], smS);
                int n_smear = 0;
                std::vector<double> surf, surf1, surf2;
                int size_x, size_y;
                for (int ism = 0; ism < p.n_smear.size(); ++ism) {
                    int smear = p.n_smear[ism];
                    smear_polyakov_field(smS, smear - n_smear, p.smear_coeff);
                    n_smear = smear;
                    tsmS = smS;
                    if (p.z_smear[ism] > 0) {
                        for (int j = 0; j < p.z_smear[ism]; j++) {
                            onsites(ALL) if (X.coordinate(e_t) == 0) {
                                tsmS2[X] = tsmS[X] + p.smear_coeff * (tsmS[X + e_z] + tsmS[X - e_z]);
                            }
                            onsites(ALL) if (X.coordinate(e_t) == 0) {
                                tsmS[X] = tsmS2[X] / (1 + 2 * p.smear_coeff);
                            }
                        }
                    }
                    if(n_smear > 0) {
                        measure_interface_spectrum(tsmS, e_z, surface_level, n_smear, idump, p,
                                                avp12, avp21, dsloc, first_pow);

                        hila::out0 << "SMEARFT" << n_smear << " ";
                        double meanz = measure_mean_interface_ft(smS, e_z, surf, size_x, size_y);
                        hila::out0 << string_format("z_mid=% 6.2f, ", meanz);

                        if (hila::myrank() == 0) {
                            constexpr int pow_size = 200;
                            std::vector<double> npow(pow_size, 0);
                            std::vector<int> hits(pow_size, 0);
                            if (meanz > 0.0 && meanz < (double)lattice.size(e_z)) {
                                spectraldensity_surface(surf, size_x, size_y, npow, hits);
                            } else {
                                int area = size_x * size_y;
                                for (int i = 0; i < area; ++i) {
                                    int x = i % size_x;
                                    int y = i / size_x;
                                    x = (x <= size_x / 2) ? x : (size_x - x);
                                    y = (y <= size_y / 2) ? y : (size_y - y);

                                    int k = x * x + y * y;
                                    if (k < pow_size) {
                                        hits[k]++;
                                    }
                                }
                            }

                            bwrite_to_file_header<3, 2 + pow_size> psh;
                            psh.ihead[0] = NCOLOR;
                            psh.ihead[1] = n_smear;
                            psh.ihead[2] = pow_size;
                            psh.fhead[0] = p.beta;
                            psh.fhead[1] = p.smear_coeff;
                            int64_t npowmeas = 0;
                            std::vector<double> powspec(pow_size);
                            for (int ipow = 0; ipow < pow_size; ++ipow) {
                                if (hits[ipow] > 0) {
                                    psh.fhead[2 + npowmeas] = ipow;
                                    powspec[npowmeas] = npow[ipow] / hits[ipow];
                                    ++npowmeas;
                                }
                            }
                            powspec.resize(npowmeas);
                            psh.fname = string_format("profile_ft_nsm%04d", n_smear);
                            bwrite_to_file(psh, powspec, idump, first_pow);
                        }
                        bool okift = 0;
                        if (lattice.size(e_z) * 5 / 9 < meanz < lattice.size(e_z) * 8 / 9) {
                            measure_interface_ft(smS, e_z, (double)surface_level, surf1, surf2, size_x,
                                                 size_y);
                            okift = true;
                        }
                        if (hila::myrank() == 0) {
                            constexpr int pow_size = 200;
                            std::vector<double> npow(pow_size, 0);
                            std::vector<int> hits(pow_size, 0);
                            bwrite_to_file_header<3, 2 + pow_size> psh;
                            psh.ihead[0] = NCOLOR;
                            psh.ihead[1] = n_smear;
                            psh.ihead[2] = pow_size;
                            psh.fhead[0] = p.beta;
                            psh.fhead[1] = p.smear_coeff;
                            psh.fname = string_format("profile_ft2_nsm%04d", n_smear);
                            if(okift) {
                                spectraldensity_surface(surf1, size_x, size_y, npow, hits);
                                spectraldensity_surface(surf2, size_x, size_y, npow, hits);
                            } else {
                                long area = size_x * size_y;
                                for (int i = 0; i < area; ++i) {
                                    int x = i % size_x;
                                    int y = i / size_x;
                                    x = (x <= size_x / 2) ? x : (size_x - x);
                                    y = (y <= size_y / 2) ? y : (size_y - y);

                                    int k = x * x + y * y;
                                    if (k < pow_size) {
                                        hits[k]++;
                                    }
                                }
                            }
                            int64_t npowmeas = 0;
                            std::vector<double> powspec(pow_size, 0.0);
                            for (int ipow = 0; ipow < pow_size; ++ipow) {
                                if (hits[ipow] > 0) {
                                    psh.fhead[2 + npowmeas] = ipow;
                                    powspec[npowmeas] = npow[ipow] / hits[ipow];
                                    ++npowmeas;
                                }
                            }
                            powspec.resize(npowmeas);
                            bwrite_to_file(psh, powspec, idump, first_pow);
                        }
                    
                        if(ism == p.n_smear.size() - 1) {
                            double meanz0 = (double)lattice.size(e_z) * 3.0 / 4.0;
                            int dmeanz= (int)(meanz0 - meanz);
                            if(dmeanz != 0) {
                                hila::out0 << "CENTERING in " << e_z << "-direction, shifting by " << dmeanz << " sites\n";
                                while (dmeanz > 0) {
                                    translate_config(U, e_z);
                                    --dmeanz;
                                    meanz += 1.0;
                                }
                                while (dmeanz < 0) {
                                    translate_config(U, opp_dir(e_z));
                                    ++dmeanz;
                                    meanz -= 1.0;
                                }
                                hila::out0 << string_format(" --> z_mid=% 6.2f\n", meanz);
                            }
                        }
                    }

                    if (p.n_dump_polyakov && (trajectory + 1) % p.n_dump_polyakov == 0) {
                        Field<float> pl;
                        onsites (ALL) {
                            if (X.coordinate(e_t) == 0) {
                                pl[X] = smS[X];
                            } else {
                                pl[X] = 0;
                            }
                        }
                        int icdump = (trajectory + 1) / p.n_dump_polyakov;
                        std::string dump_file =
                            string_format("poly_dump_%04d_nsm%04d", icdump, n_smear);
                        pl.config_slice_write(dump_file, {-1, -1, -1, 0});
                    }
                }

                first_pow = false;

                if(p.n_tune_poly_range > 0) {
                    int64_t tidump = idump % p.n_tune_poly_range;

                    if(idump < p.n_tune_poly_range_max) {
                        gavp12u += (avp12 - avp12ul[tidump]) / p.n_tune_poly_range;
                        avp12ul[tidump] = avp12;
                        gavp12l += (avp12 - avp12ll[tidump]) / p.n_tune_poly_range;
                        avp12ll[tidump] = avp12;

                        p.poly_min = (1.0 - 0.5 * p.poly_rel_tol) * 0.5 * gavp12l;
                        p.poly_max = (1.0 + 0.5 * p.poly_rel_tol) * 0.5 * gavp12u;
                    }

                    gdsloc += (dsloc - dslocl[tidump]) / p.n_tune_poly_range;
                    dslocl[tidump] = dsloc;

                    hila::out0 << string_format(
                        "gavp12=% 0.7f, dsloc=% 6.2f, poly_min=% 0.7f, poly_max=% 0.7f\n", 0.5 * (gavp12u + gavp12l),
                        gdsloc, p.poly_min, p.poly_max);
                }

                if (p.tune_beta > 0 && nf_p_new > 0 && idump > p.n_tune_poly_range_max / 4 &&
                    (p.poly_max - p.poly_min) < 0.51 * p.poly_rel_tol * (p.poly_max + p.poly_min)) {
                    
                    f_p_new /= nf_p_new;
                    hila::out0 << string_format("f_p_new=% 0.7e", f_p_new);
                    if (f_p_new >= p.poly_max) {
                        double dbeta =
                            -p.tune_beta_incr * (f_p_new - p.poly_max) / (p.poly_max - p.poly_min);
                        hila::out0 << string_format(", dbeta=% 0.7e\n", dbeta);
                        p.beta += dbeta;
                    } else if (f_p_new <= p.poly_min) {
                        double dbeta =
                            p.tune_beta_incr * (p.poly_min - f_p_new) / (p.poly_max - p.poly_min);
                        hila::out0 << string_format(", dbeta=% 0.7e\n", dbeta);
                        p.beta += dbeta;
                    } else {
                        hila::out0 << string_format(", dbeta=% 0.7e\n", 0);
                    }

                    hila::out0 << string_format("beta=% 0.12f\n", p.beta);

                    if (hila::myrank() == 0) {
                        // write the tuned beta value:
                        std::ofstream outf;
                        outf.open("tuned_beta_value", std::ios::out | std::ios::trunc);
                        outf << "beta_tuned " << p.beta << '\n';
                        outf.close();
                    }
                }
                f_p_new = 0;
                nf_p_new = 0;
            }
            if (p.n_dump_sts_polyakov && (trajectory + 1) % p.n_dump_sts_polyakov == 0) {
                // stout type smearing test
                VectorField<mygroup> smS00;
                smS00 = U;
                measure_polyakov_field_full(U[e_t], smS00[e_t]);

                int n_smear = 0;
                for (int ism = 0; ism < p.n_smear.size(); ++ism) {
                    int smear = p.n_smear[ism];
                    smear_spat_field_full_alldir(smS00, p.smear_coeff, smear - n_smear);
                    if (smear > n_smear) {
                        n_smear = smear;
                    }

                    Field<float> pl;
                    onsites (ALL) {
                        pl[X] = real(trace(smS00[e_t][X]));
                    }

                    int icdump = (trajectory + 1) / p.n_dump_sts_polyakov;
                    for (int tslice = 0; tslice < lattice.size(e_t); ++tslice) {
                        std::string dump_file =
                            string_format("poly_dump_stout-type_smear_%04d_%03d_nsm%04d", icdump, tslice, n_smear);
                        pl.config_slice_write(dump_file, {-1, -1, -1, tslice});
                    }
                }
            }
        }

        //if (p.n_profile && (trajectory + 1) % p.n_profile == 0) {
            //measure_polyakov_profile(U);
            //measure_plaq_profile(U);
        //}
        if (p.n_profile && (trajectory + 1) % p.n_profile == 0) {
            int icdump = (trajectory + 1) / p.n_profile;
            bwrite_to_file_header<2, 2> polyprofh;
            polyprofh.ihead[0] = NCOLOR;
            polyprofh.ihead[1] = 0;
            polyprofh.fhead[0] = p.beta;
            polyprofh.fhead[1] = p.smear_coeff;
            polyprofh.fname = "poly_prof";
            auto profile = measure_polyakov_profile(U, e_z);
            bwrite_to_file(polyprofh, profile, icdump, first_prof);
            first_prof = false;
        }

        hila::out0 << "Measure_end " << trajectory << " time " << hila::gettime() << std::endl;

        measure_timer.stop();
        

        run = !hila::time_to_finish();
        if (!run || (p.n_save > 0 && (trajectory + 1) % p.n_save == 0)) {
            checkpoint(U, p.config_file, p.n_trajectories, trajectory);
            if(p.n_tune_poly_range > 0) {
                if (hila::myrank() == 0) {
                    // write the poly range limits:
                    std::ofstream outf;
                    outf.open("poly_range_limits", std::ios::out | std::ios::trunc);
                    outf << "gavp12l " << gavp12l << '\n';
                    outf << "gavp12u " << gavp12u << '\n';
                    outf << "gdsloc " << gdsloc << '\n';
                    outf.close();
                }
            }
        }
    }

    hila::finishrun();
}
