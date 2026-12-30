#include "camera_clock.hpp"
#include <iostream>
#include <iomanip>

int main() {
    r8::CaptureClock clock;
    r8::Metadata m;
    std::cout<<std::setprecision(12);
    while(m.read(std::cin)) {
        auto x=clock.update(m);
        std::cout<<m.index<<" "<<x.reason<<" "<<x.center<<" "<<x.readout<<" "
                 <<x.slope<<" "<<x.residual_ms<<" "<<clock.resets<<"\n";
    }
    return std::cin.eof()?0:1;
}
